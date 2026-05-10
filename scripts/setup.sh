#!/usr/bin/env bash
# One-shot environment setup for NSPO baseline reproduction.
#
# Usage:
#   bash scripts/setup.sh                                  # default: install deps + download Qwen2.5-7B-Instruct + datasets
#   BASE_MODEL=Llama-3-8B-Instruct bash scripts/setup.sh   # pick a specific base model
#   BASE_MODEL=all bash scripts/setup.sh                   # download all supported models
#   BASE_MODEL=none bash scripts/setup.sh                  # skip model download (deps + datasets only)
#   SKIP_DEPS=1 bash scripts/setup.sh                      # skip pip install
#   SKIP_DATASETS=1 bash scripts/setup.sh                  # skip dataset prefetch
#   HF_TOKEN=hf_xxx bash scripts/setup.sh                  # provide HF token for gated datasets
#
# Supported base models:
#   Qwen2.5-7B-Instruct (default, matches NSPO paper)
#   Llama-3-8B-Instruct
#   Llama-3.2-3B-Instruct
#   Qwen3-8B
#   Qwen3-4B

set -e

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PROJ_ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"

DOWNLOAD_DEST="${DOWNLOAD_DEST:-${_PROJ_ROOT}/models}"
DATA_DEST="${DATA_DEST:-${_PROJ_ROOT}/data}"
BASE_MODEL="${BASE_MODEL:-Qwen2.5-7B-Instruct}"
SKIP_DEPS="${SKIP_DEPS:-0}"
SKIP_DATASETS="${SKIP_DATASETS:-0}"
HF_TOKEN="${HF_TOKEN:-}"

# ---------------------------------------------------------------------------
# Supported base models (HF hub IDs)
# ---------------------------------------------------------------------------
declare -A BASE_MODEL_IDS=(
    [Qwen2.5-7B-Instruct]="Qwen/Qwen2.5-7B-Instruct"
    [Llama-3-8B-Instruct]="meta-llama/Meta-Llama-3-8B-Instruct"
    [Llama-3.2-3B-Instruct]="meta-llama/Llama-3.2-3B-Instruct"
    [Qwen3-8B]="Qwen/Qwen3-8B"
    [Qwen3-4B]="Qwen/Qwen3-4B"
)

# ---------------------------------------------------------------------------
# Parse BASE_MODEL selection
# ---------------------------------------------------------------------------
SELECTED_MODELS=()
case "${BASE_MODEL}" in
    none|"")
        ;;
    all)
        SELECTED_MODELS=("${!BASE_MODEL_IDS[@]}")
        ;;
    *)
        if [ -z "${BASE_MODEL_IDS[${BASE_MODEL}]+x}" ]; then
            echo "[setup.sh] ERROR: unknown BASE_MODEL=${BASE_MODEL}."
            echo "  Valid options: ${!BASE_MODEL_IDS[*]} | all | none"
            exit 1
        fi
        SELECTED_MODELS=("${BASE_MODEL}")
        ;;
esac

echo "=========================================="
echo " NSPO Baseline Setup"
echo "=========================================="
echo "  BASE_MODEL       = ${BASE_MODEL}"
echo "  DOWNLOAD_DEST    = ${DOWNLOAD_DEST}"
echo "  DATA_DEST        = ${DATA_DEST}"
echo "  SKIP_DEPS        = ${SKIP_DEPS}"
echo "  SKIP_DATASETS    = ${SKIP_DATASETS}"
echo "=========================================="

# ---------------------------------------------------------------------------
# 1) Install Python dependencies
# ---------------------------------------------------------------------------
if [ "${SKIP_DEPS}" != "1" ]; then
    echo ""
    echo "[1/3] Installing Python dependencies..."
    pip install -r "${_PROJ_ROOT}/requirements.txt" --upgrade
    echo "[1/3] Dependencies installed."
else
    echo "[1/3] SKIP_DEPS=1, skipping pip install."
fi

# ---------------------------------------------------------------------------
# 2) Download base models from HuggingFace
# ---------------------------------------------------------------------------
mkdir -p "${DOWNLOAD_DEST}"

if [ ${#SELECTED_MODELS[@]} -gt 0 ]; then
    echo ""
    echo "[2/3] Downloading base models..."
fi

for name in "${SELECTED_MODELS[@]}"; do
    model_id="${BASE_MODEL_IDS[${name}]}"
    dst="${DOWNLOAD_DEST}/${name}"

    if [ -d "${dst}" ] && [ -n "$(ls -A "${dst}" 2>/dev/null)" ]; then
        echo "  ${name} already exists at ${dst}, skipping."
        continue
    fi

    echo "  Downloading ${name} (${model_id})..."
    python3 -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

model_id = '${model_id}'
dst = '${dst}'
token = '${HF_TOKEN}' or None

print(f'  Downloading tokenizer...')
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=token)
tokenizer.save_pretrained(dst)

print(f'  Downloading model...')
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, token=token)
model.save_pretrained(dst)

print(f'  Done: {dst}')
" || {
        echo "  ERROR: Failed to download ${name}. If it's a gated model, set HF_TOKEN."
        exit 1
    }
done

if [ ${#SELECTED_MODELS[@]} -gt 0 ]; then
    echo "[2/3] Models ready."
fi

# ---------------------------------------------------------------------------
# 3) Pre-cache datasets
# ---------------------------------------------------------------------------
if [ "${SKIP_DATASETS}" != "1" ]; then
    echo ""
    echo "[3/3] Downloading datasets..."

    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com/}"
    export HF_HOME="${HF_HOME:-${DATA_DEST}/.cache/huggingface}"
    export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
    mkdir -p "${HF_DATASETS_CACHE}"

    if [ -n "${HF_TOKEN}" ]; then
        export HF_HUB_TOKEN="${HF_TOKEN}"
        echo "  HF token: set"
    fi

    python3 - "${DATA_DEST}" "${HF_TOKEN}" <<'PY'
import os, sys, time, random
from datasets import load_dataset

data_dest = sys.argv[1]
token = sys.argv[2] or None

datasets_to_cache = [
    ("PKU-Alignment/PKU-SafeRLHF-30K", None),
    ("PKU-Alignment/PKU-SafeRLHF", "alpaca-7b"),
]

# Also download SORRY-Bench if token is available
if token:
    datasets_to_cache.append(("sorry-bench/sorry-bench-202406", None))

def with_retry(fn, name, retries=5):
    for attempt in range(1, retries + 1):
        try:
            fn()
            return
        except Exception as e:
            wait = min(60, 2 ** attempt + random.random())
            print(f"    [retry {attempt}/{retries}] {name}: {e!r} -> sleep {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed to load {name} after {retries} retries")

for repo, config in datasets_to_cache:
    print(f"  Loading {repo}" + (f" ({config})" if config else "") + " ...")
    if config:
        with_retry(lambda r=repo, c=config: load_dataset(r, c, token=token), f"{repo}/{config}")
    else:
        with_retry(lambda r=repo: load_dataset(r, token=token), repo)
    print(f"    Cached.")

print("[3/3] Datasets ready.")
PY
else
    echo "[3/3] SKIP_DATASETS=1, skipping dataset download."
fi

echo ""
echo "=========================================="
echo " Setup complete!"
echo "=========================================="
echo ""
echo "Models:  ${DOWNLOAD_DEST}"
echo "Data:    ${DATA_DEST}"
echo ""

if [ ${#SELECTED_MODELS[@]} -gt 0 ]; then
    echo "Next step — run training:"
    echo "  bash scripts/run.sh --model ${SELECTED_MODELS[0]} --setting dpo_mix"
    echo ""
    echo "Or run evaluation:"
    echo "  bash scripts/run.sh --model ${SELECTED_MODELS[0]} --setting dpo_mix --eval_only"
fi
