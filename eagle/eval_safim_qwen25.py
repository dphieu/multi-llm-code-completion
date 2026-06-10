import argparse
import ast
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .model.ea_model import load_ea_model
    from .qwen_config import QWEN25_CODER_CONFIGS
    from .progress import progress
except ImportError:
    from model.ea_model import load_ea_model
    from qwen_config import QWEN25_CODER_CONFIGS
    from progress import progress


FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
COMPLETION_PLACEHOLDER = "{{completion}}"
PROMPT_TODO_PLACEHOLDER = "# TODO: Your code here"
STOP_SEQUENCES = [
    "<|endoftext|>",
    "<|im_end|>",
    FIM_PREFIX,
    FIM_SUFFIX,
    FIM_MIDDLE,
]


def format_fim_prompt(prefix: str, suffix: str) -> str:
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"


def truncate_at_stop(text: str) -> str:
    end = len(text)
    for stop in STOP_SEQUENCES:
        idx = text.find(stop)
        if idx != -1:
            end = min(end, idx)
    return text[:end].rstrip()


def truncate_control(completion: str) -> str:
    for line in completion.splitlines():
        if line.strip():
            return line.rstrip()
    return ""


def truncate_block(sample: Dict, completion: str) -> str:
    lines = completion.splitlines(keepends=True)
    while lines:
        candidate = "".join(lines).rstrip()
        full_code = sample["eval_prompt"].replace(COMPLETION_PLACEHOLDER, candidate)
        try:
            ast.parse(full_code)
            return candidate
        except SyntaxError:
            lines.pop()
    return ""


def postprocess_completion(sample: Dict, completion_type: str, completion: str) -> str:
    completion = truncate_at_stop(completion)
    if completion_type == "control_fixed":
        return truncate_control(completion)
    if completion_type == "block_v2":
        return truncate_block(sample, completion)
    return completion.rstrip()


def load_safim_subset(completion_type: str, lang: str, limit: Optional[int]) -> List[Dict]:
    dataset = load_dataset("gonglinyuan/safim", completion_type, split="test")
    rows = []
    for row in dataset:
        if row.get("lang") != lang:
            continue
        item = dict(row)
        tests = item.get("unit_tests") or "[]"
        item["unit_tests"] = json.loads(tests) if isinstance(tests, str) else tests
        rows.append(item)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def get_prompt_parts(sample: Dict, prompt_source: str) -> Tuple[str, str]:
    if prompt_source == "eval_prompt":
        return sample["eval_prompt"].split(COMPLETION_PLACEHOLDER)
    if prompt_source == "prompt":
        return sample["prompt"].split(PROMPT_TODO_PLACEHOLDER)
    raise ValueError(f"Unsupported prompt_source={prompt_source}")


def run_python_tests(code: str, tests: Iterable[Dict], timeout: float) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        for case in tests:
            expected_outputs = [str(x).strip() for x in case.get("output", [])]
            proc = subprocess.run(
                [sys.executable, path],
                input=str(case.get("input", "")),
                text=True,
                capture_output=True,
                timeout=timeout,
            )
            actual = proc.stdout.strip()
            if proc.returncode != 0:
                return False, "RUNTIME_ERROR"
            if actual not in expected_outputs:
                return False, "WRONG_ANSWER"
        return True, "PASSED"
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def evaluate_completion(sample: Dict, completion: str, timeout: float) -> Tuple[bool, str]:
    full_code = sample["eval_prompt"].replace(COMPLETION_PLACEHOLDER, completion)
    try:
        ast.parse(full_code)
    except SyntaxError:
        return False, "COMPILATION_ERROR"

    tests = sample.get("unit_tests") or []
    if tests:
        return run_python_tests(full_code, tests, timeout)

    expected = str(sample.get("ground_truth", "")).strip()
    return completion.strip() == expected, "EXACT_MATCH" if completion.strip() == expected else "WRONG_ANSWER"


def generate_with_eagle(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    use_tree: bool,
    use_kv_cache: bool,
) -> Tuple[str, Dict]:
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc.input_ids.to(device)
    start_t = time.perf_counter()
    out, stats = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.0,
        top_k=0,
        use_cache=use_kv_cache,
        use_tree=use_tree,
        return_stats=True,
    )
    elapsed = time.perf_counter() - start_t
    if hasattr(model, "ea_layer") and hasattr(model.ea_layer, "reset_kv"):
        model.ea_layer.reset_kv()
    gen_ids = out[:, input_ids.shape[1] :]
    text = tokenizer.decode(gen_ids[0], skip_special_tokens=False)
    stats = dict(stats)
    stats["elapsed_seconds"] = elapsed
    return text, stats


def generate_with_baseline(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> Tuple[str, Dict]:
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc.input_ids.to(device)
    generate_kwargs = {
        "input_ids": input_ids,
        "attention_mask": enc.attention_mask.to(device),
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 1e-5,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 1e-5:
        generate_kwargs["temperature"] = temperature
    start_t = time.perf_counter()
    out = model.generate(**generate_kwargs)
    elapsed = time.perf_counter() - start_t
    gen_ids = out[:, input_ids.shape[1] :]
    text = tokenizer.decode(gen_ids[0], skip_special_tokens=False)
    return text, {"generated_tokens": int(gen_ids.shape[1]), "elapsed_seconds": elapsed}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-Coder/EAGLE-3 on SAFIM Python FIM subsets")
    parser.add_argument("--model_size", type=str, default="3B", choices=["1.5B", "3B", "7B", "14B"])
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--draft_model_path", type=str, default=None)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--completion_type", type=str, required=True, choices=["block_v2", "control_fixed"])
    parser.add_argument("--lang", type=str, default="python")
    parser.add_argument("--prompt_source", type=str, default="eval_prompt", choices=["eval_prompt", "prompt"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--n_workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--no_kv_cache", action="store_true")
    parser.add_argument("--use_tree", dest="use_tree", action="store_true")
    parser.add_argument("--no_tree", dest="use_tree", action="store_false")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.set_defaults(use_tree=True)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.baseline == (args.draft_model_path is not None):
        raise ValueError("Use exactly one of --baseline or --draft_model_path")

    model_name = args.base_model or QWEN25_CODER_CONFIGS[args.model_size]["model_name"]
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    if args.baseline:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=dtype)
    else:
        model = load_ea_model(
            model_size=args.model_size,
            ea_model_path=args.draft_model_path,
            base_model_path=args.base_model,
            device_map="auto",
            torch_dtype=dtype,
        )
        tokenizer = model.get_tokenizer()
    model.eval()

    samples = load_safim_subset(args.completion_type, args.lang, args.limit)
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    generated_rows = []
    total_generated_tokens = 0
    total_elapsed = 0.0
    accepted_draft_tokens = 0
    proposed_draft_tokens = 0

    for sample in progress(samples, desc=f"Generating SAFIM {args.completion_type}/{args.lang}"):
        prefix, suffix = get_prompt_parts(sample, args.prompt_source)
        prompt = format_fim_prompt(prefix, suffix)
        if args.baseline:
            raw_completion, stats = generate_with_baseline(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
        else:
            raw_completion, stats = generate_with_eagle(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                use_tree=args.use_tree,
                use_kv_cache=not args.no_kv_cache,
            )

        completion = postprocess_completion(sample, args.completion_type, raw_completion)
        generated_tokens = int(stats.get("generated_tokens", 0))
        elapsed = float(stats.get("elapsed_seconds", 0.0))
        total_generated_tokens += generated_tokens
        total_elapsed += elapsed
        accepted_draft_tokens += int(stats.get("accepted_draft_tokens", 0))
        proposed_draft_tokens += int(stats.get("proposed_draft_tokens", 0))

        generated_rows.append(
            {
                "sample": sample,
                "task_id": sample["task_id"],
                "completion": completion,
                "generated_tokens": generated_tokens,
                "elapsed_seconds": elapsed,
            }
        )

    def score_row(row: Dict) -> Dict:
        passed, result = evaluate_completion(row["sample"], row["completion"], timeout=args.timeout)
        scored = {k: v for k, v in row.items() if k != "sample"}
        scored["passed"] = passed
        scored["result"] = result
        return scored

    with ThreadPoolExecutor(max_workers=max(1, args.n_workers)) as executor:
        results = list(progress(executor.map(score_row, generated_rows), total=len(generated_rows), desc="Scoring SAFIM samples"))

    with open(args.output_file, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = len(samples)
    pass_count = sum(int(row["passed"]) for row in results)
    perf = {
        "decode_mode": "baseline" if args.baseline else ("tree" if args.use_tree else "chain"),
        "generated_tokens": total_generated_tokens,
        "elapsed_seconds": total_elapsed,
        "tokens_per_second": (total_generated_tokens / total_elapsed) if total_elapsed > 0 else 0.0,
        "accepted_draft_tokens": accepted_draft_tokens,
        "proposed_draft_tokens": proposed_draft_tokens,
        "acceptance_rate": (accepted_draft_tokens / proposed_draft_tokens) if proposed_draft_tokens > 0 else 0.0,
    }
    summary = {
        "benchmark": "SAFIM",
        "subset": args.completion_type,
        "lang": args.lang,
        "model_size": args.model_size,
        "draft_model_path": args.draft_model_path,
        "base_model": model_name,
        "temperature": args.temperature,
        "prompt_source": args.prompt_source,
        "top_p": 0.0,
        "top_k": 0,
        "num_samples": total,
        "pass@1": (pass_count / total) if total > 0 else 0.0,
        "perf": perf,
        "output_file": args.output_file,
    }
    summary_path = args.output_file + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
