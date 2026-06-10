import argparse
import json
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import deepspeed
import torch
from accelerate.utils import set_seed
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler, random_split
from transformers import AutoTokenizer, get_scheduler

try:
    from ..progress import progress
    from ..qwen_config import EAGLE3Config, QWEN25_CODER_CONFIGS, get_eagle3_spec
    from .fim_data import JsonlTextDataset, FIMCollator, CausalCollator, build_draft_vocab_mapping
    from .fim_model import Qwen25FimDraftModel
except ImportError:
    from progress import progress
    from qwen_config import EAGLE3Config, QWEN25_CODER_CONFIGS, get_eagle3_spec
    from fim_data import JsonlTextDataset, FIMCollator, CausalCollator, build_draft_vocab_mapping
    from fim_model import Qwen25FimDraftModel

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EAGLE-3 draft model for Qwen2.5-Coder with DeepSpeed.")
    parser.add_argument("--model_size", type=str, default="1.5B", choices=["1.5B", "3B", "7B", "14B"])
    parser.add_argument("--base_model", "--basepath", dest="base_model", type=str, default=None)
    parser.add_argument("--train_path", "--trainpath", dest="train_path", type=str, required=True)
    parser.add_argument("--output_dir", "--savedir", dest="output_dir", type=str, required=True)
    parser.add_argument("--max_length", "--max_len", dest="max_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", "--num_epochs", dest="num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--eval_split_ratio", type=float, default=0.02)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ttt_length", type=int, default=7)
    parser.add_argument("--ttt_decay", type=float, default=0.8)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--target_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--feature_layers", type=str, default=None)
    parser.add_argument("--draft_vocab_size", type=int, default=None)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--load_head", action="store_true")
    parser.add_argument("--collator", type=str, default="fim", choices=["fim", "causal"])
    parser.add_argument("--use_gating", dest="use_gating", action="store_true")
    parser.add_argument("--no_gating", dest="use_gating", action="store_false")
    parser.set_defaults(use_gating=False)
    parser.add_argument("--gating_mode", type=str, default="delta", choices=["residual", "context", "delta"])
    parser.add_argument("--gating_reduction_factor", type=int, default=16)
    parser.add_argument("--gating_gate_on_layer", type=str, default="late", choices=["late", "mid", "all"])
    parser.add_argument("--gating_init_res_scale", type=float, default=0.0)
    parser.add_argument("--gating_init_proj_from_fc_chunks", action="store_true")
    parser.add_argument("--init_from_checkpoint", type=str, default=None)
    parser.add_argument(
        "--reset_optimizer_on_resume",
        action="store_true",
        help="Load module weights from a DeepSpeed checkpoint but start a fresh optimizer/scheduler run.",
    )
    parser.add_argument("--progress_mode", type=str, default="log", choices=["bar", "log", "quiet"])
    parser.add_argument("--progress_log_file", type=str, default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--local_rank", type=int, default=-1)
    parser = deepspeed.add_config_arguments(parser)
    return parser.parse_args()

def default_ds_config_path() -> str:
    return os.path.join(os.path.dirname(__file__), "ds_config.json")

def load_ds_config(path: Optional[str]) -> Dict[str, Any]:
    if path is None:
        path = default_ds_config_path()
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_runtime_ds_config(args: argparse.Namespace, ds_config: Dict[str, Any]) -> Dict[str, Any]:
    runtime_config = json.loads(json.dumps(ds_config))
    runtime_config["train_micro_batch_size_per_gpu"] = int(args.per_device_batch_size)
    runtime_config["gradient_accumulation_steps"] = int(args.gradient_accumulation_steps)

    optimizer_cfg = runtime_config.setdefault("optimizer", {}).setdefault("params", {})
    optimizer_cfg["lr"] = float(args.learning_rate)
    optimizer_cfg["weight_decay"] = float(args.weight_decay)

    if args.bf16:
        args.target_dtype = "bfloat16"

    use_bf16 = args.target_dtype == "bfloat16"
    use_fp16 = args.target_dtype == "float16"
    runtime_config["bf16"] = {"enabled": bool(use_bf16)}
    runtime_config.setdefault(
        "fp16",
        {
            "enabled": False,
            "loss_scale": 0,
            "loss_scale_window": 1000,
            "initial_scale_power": 14,
            "hysteresis": 2,
            "min_loss_scale": 1,
        },
    )
    runtime_config["fp16"]["enabled"] = bool(use_fp16)

    return runtime_config

def materialize_runtime_ds_config(output_dir: str, ds_config: Dict[str, Any]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    resolved_path = os.path.join(output_dir, "ds_config.runtime.json")
    with open(resolved_path, "w", encoding="utf-8") as f:
        json.dump(ds_config, f, indent=2)
    return resolved_path

def parse_feature_layers(feature_layers: Optional[str], num_hidden_layers: int) -> List[int]:
    if feature_layers:
        return [int(item.strip()) for item in feature_layers.split(",") if item.strip()]
    return [min(num_hidden_layers - 1, 2), min(num_hidden_layers - 1, num_hidden_layers // 2), max(0, num_hidden_layers - 3)]

def build_optimizer(model: torch.nn.Module, args: argparse.Namespace, ds_config: Dict[str, Any]) -> AdamW:
    opt_cfg = ds_config.get("optimizer", {}).get("params", {})
    lr = float(opt_cfg.get("lr", args.learning_rate) or args.learning_rate)
    betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
    weight_decay = float(opt_cfg.get("weight_decay", args.weight_decay))
    eps = float(opt_cfg.get("eps", 1e-10))

    named_params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    decay_params = [
        param for name, param in named_params
        if param.ndim >= 2 and "bias" not in name and "norm" not in name.lower()
    ]
    no_decay_params = [
        param for name, param in named_params
        if not (param.ndim >= 2 and "bias" not in name and "norm" not in name.lower())
    ]

    param_groups = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return AdamW(param_groups, lr=lr, betas=betas, eps=eps)

def create_data_loader(dataset, batch_size: int, world_size: int, global_rank: int, shuffle: bool, num_workers: int, collator):
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=global_rank, shuffle=shuffle)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collator,
    )

def evaluate(model_engine, data_loader) -> Dict[str, float]:
    model_engine.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_steps = 0
    with torch.no_grad():
        for batch in data_loader:
            batch = {k: v.to(model_engine.device) for k, v in batch.items()}
            plosses, _, acces = model_engine(**batch)
            total_loss += float(sum(plosses) / max(len(plosses), 1))
            total_acc += float(sum(acces) / max(len(acces), 1))
            total_steps += 1
    model_engine.train()
    if total_steps == 0:
        return {"loss": 0.0, "acc": 0.0}
    return {"loss": total_loss / total_steps, "acc": total_acc / total_steps}

def save_trainable_checkpoint(save_dir: str, model, epoch: int) -> None:
    state_dict = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    torch.save(state_dict, os.path.join(save_dir, "pytorch_model.bin"))
    torch.save(
        {
            "d2t": model.d2t.detach().cpu(),
            "t2d": model.t2d.detach().cpu(),
            "target_vocab_mask": model.target_vocab_mask.detach().cpu(),
        },
        os.path.join(save_dir, "draft_vocab.pt"),
    )
    with open(os.path.join(save_dir, "trainable_state_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "epoch": epoch,
                "included_parameter_rule": "requires_grad == true",
                "included_buffers": ["d2t", "t2d", "target_vocab_mask"],
                "excluded_modules": ["target_model", "embed_tokens"],
            },
            f,
            indent=2,
        )

def save_export_last(model_engine, save_dir: str, epoch: int) -> None:
    export_dir = os.path.join(save_dir, "export-last")
    if os.path.isdir(export_dir):
        shutil.rmtree(export_dir, ignore_errors=True)
    os.makedirs(export_dir, exist_ok=True)
    model_engine.save_16bit_model(export_dir, exclude_frozen_parameters=True)
    with open(os.path.join(export_dir, "export_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "epoch": epoch,
                "format": "deepspeed_16bit",
                "exclude_frozen_parameters": True,
            },
            f,
            indent=2,
        )

def save_checkpoint_last(
    model_engine,
    save_dir: str,
    client_state: Dict[str, Any],
    metadata_files: Optional[Dict[str, str]] = None,
) -> None:
    checkpoint_dir = os.path.join(save_dir, "checkpoint-last")
    if os.path.isdir(checkpoint_dir):
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    state_dict = {
        name: param.detach().cpu()
        for name, param in model_engine.module.named_parameters()
        if param.requires_grad
    }
    torch.save(state_dict, os.path.join(checkpoint_dir, "pytorch_model.bin"))
    torch.save(
        {
            "d2t": model_engine.module.d2t.detach().cpu(),
            "t2d": model_engine.module.t2d.detach().cpu(),
            "target_vocab_mask": model_engine.module.target_vocab_mask.detach().cpu(),
        },
        os.path.join(checkpoint_dir, "draft_vocab.pt"),
    )
    with open(os.path.join(checkpoint_dir, "client_state.json"), "w", encoding="utf-8") as f:
        json.dump(client_state, f, indent=2)
    if metadata_files:
        for filename, source_path in metadata_files.items():
            if source_path and os.path.isfile(source_path):
                shutil.copy2(source_path, os.path.join(checkpoint_dir, filename))

def read_checkpoint_epoch(checkpoint_dir: str) -> int:
    client_state_path = os.path.join(checkpoint_dir, "client_state.json")
    if not (os.path.isdir(checkpoint_dir) and os.path.isfile(client_state_path)):
        return 0
    try:
        with open(client_state_path, "r", encoding="utf-8") as f:
            client_state = json.load(f)
        return int(client_state.get("epoch", -1)) + 1
    except (OSError, ValueError, json.JSONDecodeError):
        return 0

def load_client_state(checkpoint_dir: str) -> Dict[str, Any]:
    client_state_path = os.path.join(checkpoint_dir, "client_state.json")
    if not os.path.isfile(client_state_path):
        return {}
    try:
        with open(client_state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}

def resolve_resume_checkpoint(output_dir: str, resume_from_checkpoint: Optional[str]) -> Tuple[Optional[str], int]:
    candidates: List[str] = []
    if resume_from_checkpoint:
        candidates.append(resume_from_checkpoint)
    candidates.append(os.path.join(output_dir, "checkpoint-last"))

    seen = set()
    for candidate in candidates:
        normalized = os.path.abspath(candidate)
        if normalized in seen:
            continue
        seen.add(normalized)

        checkpoint_dir = normalized
        if os.path.isfile(normalized):
            checkpoint_dir = os.path.dirname(normalized)
        elif os.path.isdir(normalized) and os.path.isdir(os.path.join(normalized, "checkpoint-last")):
            checkpoint_dir = os.path.join(normalized, "checkpoint-last")

        start_epoch = read_checkpoint_epoch(checkpoint_dir)
        if start_epoch > 0 or os.path.isfile(os.path.join(checkpoint_dir, "client_state.json")):
            return checkpoint_dir, start_epoch

    return None, 0

def find_checkpoint_last(directory: str) -> Tuple[Optional[str], int]:
    checkpoint_dir = os.path.join(directory, "checkpoint-last")
    start_epoch = read_checkpoint_epoch(checkpoint_dir)
    if start_epoch > 0 or os.path.isfile(os.path.join(checkpoint_dir, "client_state.json")):
        return checkpoint_dir, start_epoch
    return None, 0

def deepspeed_checkpoint_root(output_dir: str) -> str:
    return os.path.join(output_dir, "ds-checkpoints")

def resolve_deepspeed_checkpoint_root(output_dir: str, resume_from_checkpoint: Optional[str]) -> Optional[str]:
    candidates: List[str] = []
    if resume_from_checkpoint:
        candidates.append(os.path.abspath(resume_from_checkpoint))
    candidates.append(os.path.abspath(output_dir))

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)

        roots_to_try = []
        if os.path.isdir(candidate):
            roots_to_try.append(candidate)
        elif os.path.isfile(candidate):
            roots_to_try.append(os.path.dirname(candidate))

        for root in roots_to_try:
            if os.path.basename(root) == "ds-checkpoints":
                ds_root = root
            else:
                ds_root = os.path.join(root, "ds-checkpoints")
            latest_path = os.path.join(ds_root, "latest")
            if os.path.isdir(ds_root) and os.path.isfile(latest_path):
                return ds_root

    return None

def load_vocab_map_if_present(model, resume_dir: str) -> None:
    vocab_map_path = os.path.join(resume_dir, "draft_vocab.pt")
    if not os.path.isfile(vocab_map_path):
        return
    vocab_map = torch.load(vocab_map_path, map_location="cpu")
    if "d2t" in vocab_map:
        model.d2t.copy_(vocab_map["d2t"].to(model.d2t.device))
    if "t2d" in vocab_map:
        model.t2d.copy_(vocab_map["t2d"].to(model.t2d.device))
    if "target_vocab_mask" in vocab_map:
        model.target_vocab_mask.copy_(vocab_map["target_vocab_mask"].to(model.target_vocab_mask.device))

def load_initial_weights_if_present(model, checkpoint_dir: Optional[str], global_rank: int) -> bool:
    if not checkpoint_dir:
        return False

    normalized = os.path.abspath(checkpoint_dir)
    if os.path.isfile(normalized):
        normalized = os.path.dirname(normalized)
    elif os.path.isdir(normalized) and os.path.isdir(os.path.join(normalized, "checkpoint-last")):
        normalized = os.path.join(normalized, "checkpoint-last")

    weight_path = os.path.join(normalized, "pytorch_model.bin")
    if not os.path.isfile(weight_path):
        if global_rank == 0:
            print(f"[init] No trainable checkpoint found at: {normalized}")
        return False

    checkpoint_state = torch.load(weight_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(checkpoint_state, strict=False)
    load_vocab_map_if_present(model, normalized)

    if global_rank == 0:
        print(f"[init] Loaded initialization weights from: {normalized}")
        if missing:
            print(f"[init] Missing keys after migration: {missing}")
        if unexpected:
            print(f"[init] Unexpected keys after migration: {unexpected}")
    return True

def configure_progress_output(args: argparse.Namespace) -> Optional[str]:
    if args.progress_mode == "bar":
        os.environ.pop("EAGLE_TQDM", None)
        os.environ.pop("EAGLE_TQDM_LOG", None)
        return None

    if args.progress_mode == "quiet":
        os.environ["EAGLE_TQDM"] = "0"
        os.environ.pop("EAGLE_TQDM_LOG", None)
        return None

    log_path = args.progress_log_file or os.path.join(args.output_dir, "train_progress.log")
    os.environ["EAGLE_TQDM_LOG"] = log_path
    os.environ.pop("EAGLE_TQDM", None)
    return log_path

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    progress_log_path = configure_progress_output(args)

    ds_config = load_ds_config(getattr(args, "deepspeed_config", None))
    ds_config = build_runtime_ds_config(args, ds_config)
    args.deepspeed_config = materialize_runtime_ds_config(args.output_dir, ds_config)
    train_batch_size = int(ds_config.get("train_micro_batch_size_per_gpu", args.per_device_batch_size))

    if args.model_size not in QWEN25_CODER_CONFIGS:
        raise ValueError(f"Unsupported model_size={args.model_size}. Choices: {list(QWEN25_CODER_CONFIGS.keys())}")
    size_cfg = QWEN25_CODER_CONFIGS[args.model_size]
    spec_cfg = get_eagle3_spec(args.model_size)
    base_model_name = args.base_model or size_cfg["model_name"]
    draft_vocab_size = args.draft_vocab_size or size_cfg["draft_vocab_size"]

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=args.trust_remote_code, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = JsonlTextDataset(args.train_path)
    if len(dataset) == 0:
        raise ValueError(f"Training dataset is empty: {args.train_path}")
    n_total = len(dataset)
    n_eval = max(1, int(n_total * args.eval_split_ratio))
    n_train = max(1, n_total - n_eval)
    train_set, eval_set = random_split(dataset, [n_train, n_eval])

    if args.collator == "fim":
        collator = FIMCollator(
            tokenizer=tokenizer,
            max_length=args.max_length,
        )
    else:
        collator = CausalCollator(tokenizer=tokenizer, max_length=args.max_length)

    os.makedirs(args.output_dir, exist_ok=True)
    vocab_cache_path = os.path.join(
        args.output_dir,
        f"draft_vocab_{args.collator}_{draft_vocab_size}_{args.max_length}.pt",
    )
    vocab_map = build_draft_vocab_mapping(
        dataset=train_set,
        collator=collator,
        vocab_size=size_cfg["vocab_size"],
        draft_vocab_size=draft_vocab_size,
        tokenizer=tokenizer,
        cache_path=vocab_cache_path,
    )

    feature_layer_indices = parse_feature_layers(args.feature_layers, size_cfg["num_hidden_layers"])
    training_config = {
        "gradient_checkpoint": True,
        "target_dtype": args.target_dtype,
        "train_time_test_steps": args.ttt_length,
        "feature_layer_indices": feature_layer_indices,
        "trust_remote_code": args.trust_remote_code,
        "total_tokens": spec_cfg["total_tokens"],
        "depth": spec_cfg["depth"],
        "top_k": spec_cfg["top_k"],
        "threshold": spec_cfg["threshold"],
        "use_gating": bool(args.use_gating),
        "gating_mode": args.gating_mode,
        "gating_reduction_factor": int(args.gating_reduction_factor),
        "gating_gate_on_layer": args.gating_gate_on_layer,
        "gating_init_res_scale": float(args.gating_init_res_scale),
        "gating_init_proj_from_fc_chunks": bool(args.gating_init_proj_from_fc_chunks),
    }

    draft_cfg = EAGLE3Config(
        vocab_size=size_cfg["vocab_size"],
        draft_vocab_size=draft_vocab_size,
        hidden_size=size_cfg["hidden_size"],
        intermediate_size=size_cfg["intermediate_size"],
        num_hidden_layers=1,
        num_attention_heads=size_cfg["num_attention_heads"],
        num_key_value_heads=size_cfg["num_key_value_heads"],
        head_dim=size_cfg["head_dim"],
        hidden_act=size_cfg["hidden_act"],
        max_position_embeddings=size_cfg["max_position_embeddings"],
        rms_norm_eps=size_cfg["rms_norm_eps"],
        rope_theta=size_cfg["rope_theta"],
        pretraining_tp=size_cfg["pretraining_tp"],
        tie_word_embeddings=bool(size_cfg.get("tie_word_embeddings", False) and draft_vocab_size == size_cfg["vocab_size"]),
        bias=False,
        use_gating=bool(args.use_gating),
        gating_mode=args.gating_mode,
        gating_reduction_factor=int(args.gating_reduction_factor),
        gating_gate_on_layer=args.gating_gate_on_layer,
        gating_init_res_scale=float(args.gating_init_res_scale),
        gating_init_proj_from_fc_chunks=bool(args.gating_init_proj_from_fc_chunks),
        pad_token_id=tokenizer.pad_token_id,
    )

    model = Qwen25FimDraftModel(
        config=draft_cfg,
        training_config=training_config,
        path=base_model_name,
        ds_config=ds_config,
        load_head=args.load_head,
    )
    with torch.inference_mode():
        model.set_draft_vocab(vocab_map["kept_token_ids"])

    preinit_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    preinit_rank = int(os.environ.get("RANK", "0"))
    train_loader = create_data_loader(train_set, train_batch_size, preinit_world_size, preinit_rank, True, args.num_workers, collator)
    eval_loader = create_data_loader(eval_set, train_batch_size, preinit_world_size, preinit_rank, False, args.num_workers, collator)

    optimizer = build_optimizer(model, args, ds_config)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(args.gradient_accumulation_steps, 1)))
    max_train_steps = max(1, args.num_train_epochs * steps_per_epoch)
    warmup_steps = int(max_train_steps * args.warmup_ratio)
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_train_steps,
    )

    model_engine, _, _, lr_scheduler = deepspeed.initialize(
        args=args,
        model=model,
        optimizer=optimizer,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        lr_scheduler=lr_scheduler,
    )

    global_rank = deepspeed.comm.get_rank()
    world_size = deepspeed.comm.get_world_size()

    if global_rank == 0:
        draft_cfg.save(os.path.join(args.output_dir, "config.json"))
        tokenizer.save_pretrained(args.output_dir)
        with open(os.path.join(args.output_dir, "training_meta.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_model": base_model_name,
                    "feature_layer_indices": feature_layer_indices,
                    "train_time_test_steps": args.ttt_length,
                    "collator": args.collator,
                    "draft_vocab_size": draft_vocab_size,
                    "speculative_decoding": spec_cfg,
                    "use_gating": bool(args.use_gating),
                    "gating_mode": args.gating_mode,
                    "gating_reduction_factor": int(args.gating_reduction_factor),
                    "gating_gate_on_layer": args.gating_gate_on_layer,
                    "gating_init_res_scale": float(args.gating_init_res_scale),
                    "gating_init_proj_from_fc_chunks": bool(args.gating_init_proj_from_fc_chunks),
                    "init_from_checkpoint": args.init_from_checkpoint,
                    "progress_mode": args.progress_mode,
                    "progress_log_file": progress_log_path,
                },
                f,
                indent=2,
            )

    if args.init_from_checkpoint:
        load_initial_weights_if_present(model_engine.module, args.init_from_checkpoint, global_rank)

    checkpoint_path, start_epoch = resolve_resume_checkpoint(args.output_dir, args.resume_from_checkpoint)
    ds_checkpoint_root = resolve_deepspeed_checkpoint_root(args.output_dir, args.resume_from_checkpoint)
    client_state: Dict[str, Any] = {}

    if ds_checkpoint_root:
        _, ds_client_state = model_engine.load_checkpoint(
            ds_checkpoint_root,
            tag=None,
            load_module_strict=False,
            load_optimizer_states=not args.reset_optimizer_on_resume,
            load_lr_scheduler_states=not args.reset_optimizer_on_resume,
            load_module_only=bool(args.reset_optimizer_on_resume),
        )
        if args.reset_optimizer_on_resume:
            client_state = {}
            start_epoch = 0
        elif ds_client_state:
            client_state = ds_client_state
            start_epoch = int(client_state.get("epoch", -1)) + 1
        if global_rank == 0:
            mode = "module_only_reset_optimizer" if args.reset_optimizer_on_resume else "full_state"
            print(f"[resume] Loaded DeepSpeed checkpoint from: {ds_checkpoint_root} ({mode}, start_epoch={start_epoch})")
    elif checkpoint_path:
        checkpoint_state = torch.load(os.path.join(checkpoint_path, "pytorch_model.bin"), map_location="cpu")
        model_engine.module.load_state_dict(checkpoint_state, strict=False)
        load_vocab_map_if_present(model_engine.module, checkpoint_path)
        client_state = load_client_state(checkpoint_path)
        if global_rank == 0:
            print(f"[resume] Loaded checkpoint from: {checkpoint_path} (start_epoch={start_epoch})")
    elif global_rank == 0 and args.resume_from_checkpoint:
        print(
            f"[resume] Requested checkpoint not found or invalid: {args.resume_from_checkpoint}. "
            "Starting from scratch."
        )

    train_loader = create_data_loader(train_set, train_batch_size, world_size, global_rank, True, args.num_workers, collator)
    eval_loader = create_data_loader(eval_set, train_batch_size, world_size, global_rank, False, args.num_workers, collator)

    global_step = int(client_state.get("global_step", start_epoch * steps_per_epoch))

    metrics = {"loss": 0.0, "acc": 0.0}
    ds_save_root = deepspeed_checkpoint_root(args.output_dir)
    for epoch in range(start_epoch, args.num_train_epochs):
        train_loader.sampler.set_epoch(epoch)
        model_engine.train()
        progress_bar = progress(train_loader, disable=global_rank != 0, desc=f"epoch {epoch}")

        for batch in progress_bar:
            batch = {k: v.to(model_engine.device) for k, v in batch.items()}
            plosses, _, acces = model_engine(**batch)
            weights = [args.ttt_decay ** i for i in range(len(plosses))]
            loss = sum(weight * ploss for weight, ploss in zip(weights, plosses)) / max(sum(weights), 1e-10)
            acc = sum(weight * float(acc_value) for weight, acc_value in zip(weights, acces)) / max(sum(weights), 1e-10)
            should_step_scheduler = model_engine.is_gradient_accumulation_boundary()
            model_engine.backward(loss)
            model_engine.step()
            if should_step_scheduler:
                global_step += 1
            if global_rank == 0:
                progress_bar.set_postfix(
                    loss=f"{float(loss.detach()):.4f}",
                    acc=f"{float(acc):.4f}",
                    lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
                    step=f"{global_step}",
                )

        metrics = evaluate(model_engine, eval_loader)
        if global_rank == 0:
            with open(os.path.join(args.output_dir, f"eval_epoch_{epoch}.json"), "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

        client_state = {
            "epoch": epoch,
            "global_step": global_step,
            "base_model": base_model_name,
            "feature_layer_indices": feature_layer_indices,
            "train_time_test_steps": args.ttt_length,
        }
        model_engine.save_checkpoint(
            ds_save_root,
            tag="checkpoint-last",
            client_state=client_state,
            save_latest=True,
            exclude_frozen_parameters=True,
        )
        save_checkpoint_last(
            model_engine,
            args.output_dir,
            client_state,
            metadata_files={
                "config.json": os.path.join(args.output_dir, "config.json"),
                "training_meta.json": os.path.join(args.output_dir, "training_meta.json"),
            },
        )
        if global_rank == 0:
            save_export_last(model_engine, args.output_dir, epoch)
            save_trainable_checkpoint(args.output_dir, model_engine.module, epoch)

    if global_rank == 0:
        with open(os.path.join(args.output_dir, "final_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
