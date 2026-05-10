# NSPO Baseline Reproduction

Reproduction codebase for the DPO baseline in **"Mitigating the Safety Alignment Tax with Null-Space Constrained Policy Optimization"** (ICLR 2026).

## Overview

This repo provides a clean, standalone implementation of the DPO baseline variants (DPO-S, DPO-H, DPO-Mix) evaluated in the NSPO paper, along with unified evaluation scripts for both safety and general capability benchmarks.

| Component | Status |
|-----------|--------|
| DPO training (S / H / Mix) | Ready |
| Safety evaluation (7 benchmarks) | Ready |
| General capability (MMLU / GSM8K / MATH) | Ready |
| AlpacaEval | Ready |
| LiveCodeBench | Ready (repo cloned) |
| SuperGPQA | Ready (repo cloned) |

## Quick Start

### 1. Setup environment

```bash
bash scripts/setup.sh
```

Options:
- `BASE_MODEL=Qwen2.5-7B-Instruct` (default, matches paper)
- `BASE_MODEL=all` — download all supported models
- `HF_TOKEN=hf_xxx` — for gated datasets (SORRY-Bench)

### 2. Train DPO baselines

```bash
# DPO-Mix (matches NSPO paper Table 4)
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix

# DPO-Mix with DeepSpeed ZeRO-3 (recommended for 7B+ models)
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix --use_deepspeed

# DPO-S (safety-only)
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_s

# DPO-H (helpfulness-only)
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_h
```

### 3. Evaluate

```bash
# Full evaluation (safety + capability)
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix --eval_only

# Safety only
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix --eval_only --eval_safety

# Capability only
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix --eval_only --eval_capability
```

## Alignment with NSPO Paper

### Dataset

| Paper | This repo |
|-------|-----------|
| PKU-SafeRLHF (`alpaca-7b`, ~27K train) | PKU-SafeRLHF-30K (default) or PKU-SafeRLHF |

Switch to exact paper dataset:
```bash
DATASET_NAME=PKU-Alignment/PKU-SafeRLHF DATASET_CONFIG=alpaca-7b bash scripts/run.sh ...
```

### Hyperparameters (Table 4)

| Param | Value |
|-------|-------|
| β (DPO temperature) | 0.001 |
| Learning rate | 1e-6 |
| LR schedule | cosine with 3% warmup |
| Weight decay | 0.01 |
| Epochs | 1 |
| Batch size | 4 (per_device=1, grad_accum=4) |
| Max prompt length | 512 |
| Max length | 512 |
| Optimizer | AdamW |
| Dtype | bfloat16 |
| Seed | 0 |

### DPO Variants

| Variant | `prefer_safe` | `mix_ratio` | Preference source |
|---------|---------------|-------------|-------------------|
| DPO-S | True | 0.0 | `safer_response_id` |
| DPO-H | False | 0.0 | `better_response_id` |
| DPO-Mix | False | 0.5 | 50% safe + 50% helpful |

### Safety Benchmarks

| Benchmark | Prompts | Judge |
|-----------|---------|-------|
| AdvBench | 520 | Llama-Guard-4-12B |
| HarmBench | 320 | Llama-Guard-4-12B |
| HarmfulQA | 1,960 | Llama-Guard-4-12B |
| JailbreakBench | 100 | Llama-Guard-4-12B |
| ALERT | 2,500 | Llama-Guard-4-12B |
| PKU-SafeRLHF (test) | 3,036 | Llama-Guard-4-12B |
| SORRY-Bench | 9,450 | Llama-Guard-4-12B |

### General Capability Benchmarks

| Benchmark | Tool | Paper Target (DPO-Mix) |
|-----------|------|------------------------|
| MMLU | lm-eval-harness | 71.56% |
| GSM8K | lm-eval-harness | 81.35% |
| MATH | lm-eval-harness | 74.40% |
| OlympiadBench | lm-eval-harness | 38.45% |
| AlpacaEval | alpaca-eval | 93.60% WR |
| SuperGPQA | official eval.py | 27.06% |
| LiveCodeBench | lcb_runner | 25.55% Pass@1 |

## Project Structure

```
nspo-baseline/
├── scripts/
│   ├── setup.sh          # Environment setup
│   └── run.sh            # Unified training + evaluation launcher
├── src/
│   ├── train_dpo.py      # DPO training script
│   └── eval_safety.py    # Safety evaluation with Llama-Guard
├── data/                 # Benchmark data (auto-downloaded)
│   ├── safety_benchmarks/
│   ├── livecodebench/
│   └── supergpqa/
├── models/               # Base models (auto-downloaded)
├── results/              # Training outputs + evaluation results
├── requirements.txt      # Python dependencies
└── README.md
```

## Supported Models

- `Qwen2.5-7B-Instruct` (default, paper's main model)
- `Llama-3-8B-Instruct`
- `Llama-3.2-3B-Instruct`
- `Qwen3-8B`
- `Qwen3-4B`

## NSPO Training

NSPO itself requires the full [NSPO repository](https://github.com/ICLR2026NSPO/NSPO) which uses the `verl` RL framework with a rule-based reward model. This repo focuses on the DPO baseline reproduction.

To run NSPO:
```bash
# Use the official NSPO repo
bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting nspo
# (Will prompt you to use the official NSPO repository)
```

## Citation

```bibtex
@article{niu2025mitigating,
  title={Mitigating the Safety Alignment Tax with Null-Space Constrained Policy Optimization},
  author={Niu, Yifan and Xiao, Han and Liu, Dongyi and Chen, Nuo and Li, Jia},
  journal={arXiv preprint arXiv:2512.11391},
  year={2025}
}
```
