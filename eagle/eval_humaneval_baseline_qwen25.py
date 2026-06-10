import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .progress import progress
    from .qwen_config import QWEN25_CODER_CONFIGS
except ImportError:
    from progress import progress
    from qwen_config import QWEN25_CODER_CONFIGS


FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
STOP_SEQUENCES = ["<|endoftext|>", "<|im_end|>", FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE]


def format_prompt_with_fim(prompt: str) -> str:
    return f"{FIM_PREFIX}{prompt}{FIM_SUFFIX}\n{FIM_MIDDLE}"


def truncate_completion(text: str) -> str:
    end = len(text)
    for stop in STOP_SEQUENCES:
        idx = text.find(stop)
        if idx != -1:
            end = min(end, idx)
    return text[:end].rstrip()


def load_humaneval_modules(project_root: Path):
    humaneval_root = project_root / "humaneval"
    if str(humaneval_root) not in sys.path:
        sys.path.append(str(humaneval_root))
    from human_eval.data import read_problems, write_jsonl  # type: ignore
    from human_eval.evaluation import evaluate_functional_correctness  # type: ignore
    return read_problems, write_jsonl, evaluate_functional_correctness


def build_samples(
    model,
    tokenizer,
    problems: Dict[str, Dict],
    max_new_tokens: int,
    temperature: float,
) -> tuple[List[Dict[str, str]], Dict]:
    samples = []
    total_generated_tokens = 0
    total_elapsed = 0.0
    device = next(model.parameters()).device

    for task_id, problem in progress(problems.items(), desc="Generating HumanEval baseline samples"):
        prompt = format_prompt_with_fim(problem["prompt"])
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
        completion = truncate_completion(tokenizer.decode(gen_ids[0], skip_special_tokens=False))
        total_generated_tokens += int(gen_ids.shape[1])
        total_elapsed += elapsed
        samples.append({"task_id": task_id, "completion": completion})

    perf = {
        "decode_mode": "baseline",
        "generated_tokens": total_generated_tokens,
        "elapsed_seconds": total_elapsed,
        "tokens_per_second": (total_generated_tokens / total_elapsed) if total_elapsed > 0 else 0.0,
    }
    return samples, perf


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate baseline Qwen2.5-Coder on HumanEval FIM")
    parser.add_argument("--model_size", type=str, default="3B", choices=["1.5B", "3B", "7B", "14B"])
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--sample_file", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    project_root = Path(__file__).resolve().parents[1]
    read_problems, write_jsonl, evaluate_functional_correctness = load_humaneval_modules(project_root)
    model_name = args.base_model or QWEN25_CODER_CONFIGS[args.model_size]["model_name"]
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=dtype)
    model.eval()

    samples, perf = build_samples(
        model=model,
        tokenizer=tokenizer,
        problems=read_problems(),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    os.makedirs(os.path.dirname(args.sample_file) or ".", exist_ok=True)
    write_jsonl(args.sample_file, samples)
    results = evaluate_functional_correctness(
        sample_file=args.sample_file,
        k=[1],
        n_workers=args.n_workers,
        timeout=args.timeout,
    )
    summary = {
        "model": model_name,
        "temperature": args.temperature,
        "top_p": 0.0,
        "top_k": 0,
        "humaneval": results,
        "perf": perf,
        "sample_file": args.sample_file,
    }
    with open(args.sample_file + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
