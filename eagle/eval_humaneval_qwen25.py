import argparse
import json
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Dict, List

import torch

try:
    from .model.ea_model import load_ea_model
    from .progress import progress
except ImportError:
    from model.ea_model import load_ea_model
    from progress import progress

FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
STOP_SEQUENCES = [
    "<|endoftext|>"
]

def format_prompt_with_fim(prompt: str) -> str:
    return f"{FIM_PREFIX}{prompt}{FIM_SUFFIX}\n{FIM_MIDDLE}"


def truncate_completion(text: str, stop_sequences: List[str]) -> str:
    end = len(text)
    for stop in stop_sequences:
        idx = text.find(stop)
        if idx != -1:
            end = min(end, idx)
    return text[:end].rstrip()

def _load_humaneval_modules(project_root: Path):
    humaneval_root = project_root / "humaneval"
    if str(humaneval_root) not in sys.path:
        sys.path.append(str(humaneval_root))

    from human_eval.data import read_problems, write_jsonl  # type: ignore
    from human_eval.evaluation import evaluate_functional_correctness # type: ignore

    return read_problems, write_jsonl, evaluate_functional_correctness

def build_samples(
    model,
    tokenizer,
    problems: Dict[str, Dict],
    n_samples_per_task: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    use_kv_cache: bool,
    use_tree: bool,
):
    device = next(model.parameters()).device
    samples: List[Dict[str, str]] = []
    total_generated_tokens = 0
    total_elapsed = 0.0
    total_accepted_draft = 0
    total_proposed_draft = 0

    for task_id, problem in progress(problems.items(), desc="Generating HumanEval samples"):
        prompt = format_prompt_with_fim(problem["prompt"])

        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc.input_ids.to(device)

        for _ in range(n_samples_per_task):
            start_t = time.perf_counter()
            out, stats = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                use_cache=use_kv_cache,
                use_tree=use_tree,
                return_stats=True,
            )
            if hasattr(model, "ea_layer") and hasattr(model.ea_layer, "reset_kv"):
                model.ea_layer.reset_kv()
            elapsed = time.perf_counter() - start_t

            gen_ids = out[:, input_ids.shape[1] :]
            completion = truncate_completion(
                tokenizer.decode(gen_ids[0], skip_special_tokens=False),
                STOP_SEQUENCES,
            )

            total_generated_tokens += int(stats.get("generated_tokens", int(gen_ids.shape[1])))
            total_elapsed += elapsed
            total_accepted_draft += int(stats.get("accepted_draft_tokens", 0))
            total_proposed_draft += int(stats.get("proposed_draft_tokens", 0))

            samples.append(
                {
                    "task_id": task_id,
                    "completion": completion,
                }
            )

    tokens_per_sec = (total_generated_tokens / total_elapsed) if total_elapsed > 0 else 0.0
    acceptance_rate = (total_accepted_draft / total_proposed_draft) if total_proposed_draft > 0 else 0.0
    perf = {
        "decode_mode": "tree" if use_tree else "chain",
        "generated_tokens": total_generated_tokens,
        "elapsed_seconds": total_elapsed,
        "tokens_per_second": tokens_per_sec,
        "accepted_draft_tokens": total_accepted_draft,
        "proposed_draft_tokens": total_proposed_draft,
        "acceptance_rate": acceptance_rate,
    }
    return samples, perf


@torch.no_grad()
def run_kv_cache_sanity_check(
    model,
    tokenizer,
    problems: Dict[str, Dict],
    num_tasks: int = 5,
    max_new_tokens: int = 64,
) -> bool:
    """So sánh greedy output giữa use_cache=False và use_cache=True trong chain mode."""
    device = next(model.parameters()).device
    task_items = list(problems.items())[: max(0, num_tasks)]

    all_ok = True
    for task_id, problem in progress(task_items, desc="KV cache sanity check"):
        prompt = format_prompt_with_fim(problem["prompt"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

        out_no_cache = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=0.0,
            top_k=0,
            use_cache=False,
            use_tree=False,
        )
        if hasattr(model, "ea_layer") and hasattr(model.ea_layer, "reset_kv"):
            model.ea_layer.reset_kv()
        out_cache = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=0.0,
            top_k=0,
            use_cache=True,
            use_tree=False,
        )
        if hasattr(model, "ea_layer") and hasattr(model.ea_layer, "reset_kv"):
            model.ea_layer.reset_kv()

        gen_no_cache = out_no_cache[:, input_ids.shape[1]:]
        gen_cache = out_cache[:, input_ids.shape[1]:]

        if not torch.equal(gen_no_cache, gen_cache):
            all_ok = False
            print(f"[WARN] KV cache mismatch at task {task_id}")

    if all_ok:
        print("[OK] KV cache sanity check passed in chain mode: outputs are identical in greedy mode.")
    else:
        print("[WARN] KV cache sanity check found mismatches in chain mode. Please inspect logs.")

    return all_ok

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-Coder + EAGLE-3 draft on HumanEval")
    parser.add_argument("--model_size", type=str, default="3B", choices=["1.5B", "3B", "7B", "14B"])
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--draft_model_path", type=str, required=True)
    parser.add_argument("--sample_file", type=str, default="output/humaneval_samples_eagle3.jsonl")
    parser.add_argument("--n_samples_per_task", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--n_workers", type=int, default=16)
    parser.add_argument("--k", type=str, default="1")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--no_kv_cache", action="store_true", help="Disable KV cache in EAGLE generation")
    parser.add_argument("--use_tree", dest="use_tree", action="store_true", help="Use dynamic tree decode")
    parser.add_argument("--no_tree", dest="use_tree", action="store_false", help="Disable dynamic tree decode")
    parser.add_argument("--use_gating", dest="use_gating", action="store_true", help="Override checkpoint config to enable gating")
    parser.add_argument("--no_gating", dest="use_gating", action="store_false", help="Override checkpoint config to disable gating")
    parser.add_argument("--gating_mode", type=str, default=None, choices=["residual", "context", "delta"])
    parser.add_argument("--gating_reduction_factor", type=int, default=None)
    parser.add_argument("--gating_gate_on_layer", type=str, default=None, choices=["late", "mid", "all"])
    parser.add_argument("--gating_init_res_scale", type=float, default=None)
    parser.add_argument("--gating_init_proj_from_fc_chunks", action="store_true")
    parser.add_argument("--kv_sanity_check_tasks", type=int, default=1, help="Run greedy cache consistency check on first N tasks")
    parser.add_argument("--tree_policy", type=str, default="adaptive", choices=["adaptive", "fixed"])
    parser.add_argument("--tree_total_token", type=int, default=None)
    parser.add_argument("--tree_top_k", type=int, default=None)
    parser.add_argument("--tree_depth", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.set_defaults(use_gating=None)
    parser.set_defaults(use_tree=True)
    return parser.parse_args()

def configure_tree_policy(model, args) -> None:
    if args.tree_policy != "fixed":
        return
    if args.tree_total_token is None or args.tree_top_k is None or args.tree_depth is None:
        raise ValueError("--tree_policy fixed requires --tree_total_token, --tree_top_k, and --tree_depth")

    # Qwen25CoderEAGLE3 stores draft nodes internally as total_token - 1.
    model._base_total_tokens = max(1, int(args.tree_total_token) - 1)
    model._base_top_k = max(1, int(args.tree_top_k))
    model._base_depth = max(1, int(args.tree_depth))
    model._cold_start_tree_iterations = 0
    model._cold_start_total_tokens = model._base_total_tokens
    model._cold_start_top_k = model._base_top_k
    model._cold_start_depth = model._base_depth
    model._current_decode_budget = (-1, -1, -1)

    def fixed_budget(self, acceptance_rate: float, consecutive_zero_accepts: int, remaining_tokens: int):
        return (
            max(1, min(self._base_total_tokens, remaining_tokens)),
            self._base_top_k,
            self._base_depth,
        )

    model._select_tree_budget = types.MethodType(fixed_budget, model)

def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    project_root = Path(__file__).resolve().parents[1]
    read_problems, write_jsonl, evaluate_functional_correctness = _load_humaneval_modules(project_root)

    model = load_ea_model(
        model_size=args.model_size,
        ea_model_path=args.draft_model_path,
        base_model_path=args.base_model,
        device_map="auto",
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        use_gating=args.use_gating,
        gating_mode=args.gating_mode,
        gating_reduction_factor=args.gating_reduction_factor,
        gating_gate_on_layer=args.gating_gate_on_layer,
        gating_init_res_scale=args.gating_init_res_scale,
        gating_init_proj_from_fc_chunks=args.gating_init_proj_from_fc_chunks if args.gating_init_proj_from_fc_chunks else None,
    )
    model.eval()
    configure_tree_policy(model, args)

    tokenizer = model.get_tokenizer()
    problems = read_problems()

    if args.kv_sanity_check_tasks > 0:
        run_kv_cache_sanity_check(
            model=model,
            tokenizer=tokenizer,
            problems=problems,
            num_tasks=args.kv_sanity_check_tasks,
            max_new_tokens=args.max_new_tokens,
        )

    os.makedirs(os.path.dirname(args.sample_file) or ".", exist_ok=True)

    samples, perf = build_samples(
        model=model,
        tokenizer=tokenizer,
        problems=problems,
        n_samples_per_task=args.n_samples_per_task,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        use_kv_cache=not args.no_kv_cache,
        use_tree=args.use_tree,
    )

    write_jsonl(args.sample_file, samples)

    k_values = [int(x.strip()) for x in args.k.split(",") if x.strip()]
    results = evaluate_functional_correctness(
        sample_file=args.sample_file,
        k=k_values,
        n_workers=args.n_workers,
        timeout=args.timeout,
    )

    print("HumanEval results:")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("\nPerf summary:")
    print(json.dumps(perf, indent=2, ensure_ascii=False))

    summary_path = args.sample_file + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"humaneval": results, "perf": perf}, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
