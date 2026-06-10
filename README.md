# Multi-LLM Code Completion

Multi-LLM Code Completion is an experimental Python project for applying multi-language-model speculative decoding to code completion. The implementation adapts EAGLE-3 style draft-target decoding to Qwen2.5-Coder models and evaluates the effect of draft variants, context gating, and delta gating on HumanEval and SAFIM fill-in-the-middle tasks.

The repository contains training and evaluation code only. The LaTeX report folder and JSONL experiment/data files are intentionally excluded from version control.

## Highlights

- Qwen2.5-Coder target models at 1.5B, 3B, and 7B sizes.
- EAGLE-3 draft model training for fill-in-the-middle code completion.
- Draft, context-gated, and delta-gated decoding variants.
- HumanEval and SAFIM evaluation scripts with speed, acceptance-rate, and pass@1 summaries.
- Data preparation utilities for file-level and repository-level Python FIM samples.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `eagle/` | EAGLE-3 adaptation, Qwen2.5-Coder draft model, gating modules, training, and evaluation scripts. |
| `eagle/traineagle3/` | DeepSpeed training entrypoint and FIM draft model wrapper. |
| `eagle/model/` | Compatibility layer for loading EAGLE models and KV-cache helpers. |
| `humaneval/` | Local HumanEval evaluation package. |
| `DATA/repo/` | FIM data preparation notebooks and scripts. Raw JSONL and CSV outputs are ignored. |
| `requirements.txt` | Core Python dependencies. |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

GPU training and inference require PyTorch, CUDA-compatible drivers, Transformers, Accelerate, and DeepSpeed. Install the PyTorch build that matches the target CUDA runtime before running large-model experiments.

## Example Commands

Train a draft model through the DeepSpeed entrypoint:

```bash
python -m eagle.train_draft_qwen25 \
  --model_size 3B \
  --train_path DATA/train_file_1024.jsonl \
  --output_dir checkpoints/qwen25-eagle3-3b
```

Evaluate an EAGLE draft model on HumanEval:

```bash
python -m eagle.eval_humaneval_qwen25 \
  --model_size 3B \
  --draft_model_path checkpoints/qwen25-eagle3-3b \
  --sample_file output/humaneval_3b_eagle.jsonl \
  --temperature 0.0 \
  --use_tree
```

Evaluate on SAFIM:

```bash
python -m eagle.eval_safim_qwen25 \
  --model_size 3B \
  --draft_model_path checkpoints/qwen25-eagle3-3b \
  --output_file output/safim_3b_delta_block_t0.jsonl \
  --completion_type block_v2 \
  --prompt_source eval_prompt \
  --temperature 0.0
```

## Experimental Results

The following summaries are condensed from the experiments in `chapter4_thuc_nghiem.tex` and the two aggregate tables in `tong_hop_table.tex`.

### HumanEval Speedup and Acceptance Rate

| Size | Variant | Temp 0 Speedup | Temp 0 Accept. | Temp 1 Speedup | Temp 1 Accept. |
| --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | Baseline | 1.00 | N/A | 1.00 | N/A |
| 1.5B | Draft | 1.42 | 16.14% | **1.14** | **12.18%** |
| 1.5B | Context | **1.52** | **17.22%** | 1.07 | 11.24% |
| 1.5B | Delta | 1.50 | **17.22%** | 1.09 | 11.68% |
| 3B | Baseline | 1.00 | N/A | 1.00 | N/A |
| 3B | Draft | 1.42 | 16.68% | 1.21 | 14.21% |
| 3B | Context | 1.50 | **17.71%** | **1.29** | **15.39%** |
| 3B | Delta | **1.51** | 17.50% | 1.26 | 15.07% |
| 7B | Baseline | 1.00 | N/A | 1.00 | N/A |
| 7B | Draft | 1.47 | 15.25% | 1.39 | 13.96% |
| 7B | Context | **1.60** | **16.56%** | **1.45** | **14.79%** |
| 7B | Delta | 1.54 | 15.88% | 1.36 | 13.53% |

### SAFIM Speedup and Acceptance Rate

| Size | Variant | Block T0 Speedup | Block T0 Accept. | Block T1 Speedup | Block T1 Accept. | Control T0 Speedup | Control T0 Accept. | Control T1 Speedup | Control T1 Accept. | Natural T0 Speedup | Natural T0 Accept. | Natural T1 Speedup | Natural T1 Accept. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5B | Baseline | 1.00 | N/A | **1.00** | N/A | **1.00** | N/A | **1.00** | N/A | **1.00** | N/A | **1.00** | N/A |
| 1.5B | Draft | 1.00 | 9.50% | 0.91 | 7.15% | 0.78 | 3.86% | 0.78 | 4.09% | 0.74 | 4.57% | 0.77 | 4.51% |
| 1.5B | Context | 1.14 | 11.82% | 0.98 | **9.02%** | 0.86 | 6.34% | 0.86 | 6.40% | 0.95 | 9.43% | 0.91 | 8.06% |
| 1.5B | Delta | **1.16** | **12.29%** | 0.98 | 8.83% | 0.90 | **7.03%** | 0.87 | **6.51%** | 0.94 | **9.56%** | 0.91 | **8.32%** |
| 3B | Baseline | 1.00 | N/A | 1.00 | N/A | 1.00 | N/A | 1.00 | N/A | 1.00 | N/A | 1.00 | N/A |
| 3B | Draft | 1.37 | 16.66% | **1.16** | **13.49%** | 1.41 | 16.72% | 1.13 | 12.44% | 1.35 | 16.17% | 1.05 | 12.23% |
| 3B | Context | 1.37 | 16.81% | 1.14 | 13.38% | 1.40 | 16.75% | 1.13 | 12.52% | 1.38 | 16.72% | **1.09** | **13.00%** |
| 3B | Delta | **1.41** | **17.26%** | 1.14 | 13.48% | **1.42** | **16.99%** | **1.16** | **13.16%** | **1.40** | **16.98%** | 1.07 | 12.73% |
| 7B | Baseline | 1.00 | N/A | 1.00 | N/A | 1.00 | N/A | **1.00** | N/A | 1.00 | N/A | 1.00 | N/A |
| 7B | Draft | 1.16 | 10.27% | 1.16 | 10.57% | 1.00 | 7.37% | 0.97 | 6.89% | 1.25 | 11.69% | 1.07 | 9.37% |
| 7B | Context | **1.21** | **11.24%** | **1.21** | **11.45%** | **1.04** | **8.13%** | 0.98 | **7.17%** | **1.32** | **12.97%** | **1.12** | **10.42%** |
| 7B | Delta | 1.14 | 10.13% | 1.18 | 11.01% | 1.00 | 7.60% | 0.97 | 7.09% | 1.27 | 12.37% | 1.07 | 9.60% |

## Notes

- `report/` is excluded because it contains the thesis source and figures rather than runtime code.
- `*.jsonl` and `*.jsonl.gz` are excluded to avoid publishing raw datasets, generated completions, and benchmark sample files.
- Large model checkpoints and generated outputs should be kept outside Git and recreated from scripts.
