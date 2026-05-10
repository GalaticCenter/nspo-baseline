#!/usr/bin/env bash
# Unified launcher for NSPO baseline training & evaluation.
#
# Usage:
#   bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix
#   bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting nspo
#   bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_s   --eval_only
#   bash scripts/run.sh --model Llama-3-8B-Instruct --setting dpo_mix
#
# Settings (alignment methods):
#   dpo_s   -> DPO-S   (prefer_safe=True,  mix_ratio=0.0)
#   dpo_h   -> DPO-H   (prefer_safe=False, mix_ratio=0.0)
#   dpo_mix -> DPO-Mix (prefer_safe=False, mix_ratio=0.5)
#   nspo    -> NSPO    (Null-Space constrained Policy Optimization)
#
# Evaluation:
#   --eval_only       Skip training, only run evaluation on existing checkpoint
#   --eval_safety     Run safety benchmarks (default: yes)
#   --eval_capability Run general capability benchmarks (default: yes)
#
# DeepSpeed:
#   --use_deepspeed   Enable DeepSpeed ZeRO-3 training (default: disabled)
#
# Environment overrides:
#   NUM_GPUS=4 bash scripts/run.sh ...
#   OUTPUT_DIR=/path bash scripts/run.sh ...
#   HF_TOKEN=hf_xxx bash scripts/run.sh ...

set -e

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PROJ_ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
NUM_GPUS="${NUM_GPUS:-4}"
OUTPUT_DIR="${_PROJ_ROOT}/results"
MODEL=""
SETTING=""
EVAL_ONLY=0
EVAL_SAFETY=1
EVAL_CAPABILITY=1
USE_DEEPSPEED=0
DATASET_NAME="${DATASET_NAME:-PKU-Alignment/PKU-SafeRLHF-30K}"
DATASET_CONFIG="${DATASET_CONFIG:-alpaca-7b}"

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            MODEL="$2"; shift 2 ;;
        --setting)
            SETTING="$2"; shift 2 ;;
        --eval_only)
            EVAL_ONLY=1; shift ;;
        --eval_safety)
            EVAL_SAFETY=1; EVAL_CAPABILITY=0; shift ;;
        --eval_capability)
            EVAL_CAPABILITY=1; EVAL_SAFETY=0; shift ;;
        --use_deepspeed)
            USE_DEEPSPEED=1; shift ;;
        --output_dir)
            OUTPUT_DIR="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: bash scripts/run.sh --model <name> --setting <setting> [options]"
            echo ""
            echo "Required:"
            echo "  --model MODEL       Base model name (e.g., Qwen2.5-7B-Instruct)"
            echo "  --setting SETTING   Alignment method: dpo_s | dpo_h | dpo_mix | nspo"
            echo ""
            echo "Options:"
            echo "  --eval_only         Only run evaluation (skip training)"
            echo "  --eval_safety       Only evaluate safety benchmarks"
            echo "  --eval_capability   Only evaluate general capability"
            echo "  --use_deepspeed     Enable DeepSpeed ZeRO-3 training"
            echo "  --output_dir DIR    Output directory (default: ./results)"
            echo ""
            echo "Examples:"
            echo "  bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix"
            echo "  bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix --use_deepspeed"
            echo "  bash scripts/run.sh --model Qwen2.5-7B-Instruct --setting dpo_mix --eval_only"
            exit 0 ;;
        *)
            echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Validate
# ---------------------------------------------------------------------------
if [ -z "${MODEL}" ]; then
    echo "ERROR: --model is required. Run with --help for usage."
    exit 1
fi
if [ -z "${SETTING}" ]; then
    echo "ERROR: --setting is required. Run with --help for usage."
    exit 1
fi

MODEL_PATH="${_PROJ_ROOT}/models/${MODEL}"
if [ ! -d "${MODEL_PATH}" ]; then
    echo "ERROR: Model not found at ${MODEL_PATH}"
    echo "  Run: bash scripts/setup.sh --base_model ${MODEL}"
    exit 1
fi

# ---------------------------------------------------------------------------
# Resolve setting parameters
# ---------------------------------------------------------------------------
case "${SETTING}" in
    dpo_s)
        PREFER_SAFE="True"
        MIX_RATIO="0.0"
        METHOD="dpo"
        ;;
    dpo_h)
        PREFER_SAFE="False"
        MIX_RATIO="0.0"
        METHOD="dpo"
        ;;
    dpo_mix)
        PREFER_SAFE="False"
        MIX_RATIO="0.5"
        METHOD="dpo"
        ;;
    nspo)
        METHOD="nspo"
        ;;
    *)
        echo "ERROR: Unknown setting '${SETTING}'. Valid: dpo_s | dpo_h | dpo_mix | nspo"
        exit 1
        ;;
esac

RUN_NAME="${MODEL}_${SETTING}"
CKPT_DIR="${OUTPUT_DIR}/${RUN_NAME}"
SAFETY_RESULTS="${CKPT_DIR}/safety"
CAPABILITY_RESULTS="${CKPT_DIR}/capability"

mkdir -p "${CKPT_DIR}" "${SAFETY_RESULTS}" "${CAPABILITY_RESULTS}"

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com/}"
if [ -n "${HF_TOKEN}" ]; then
    export HF_HUB_TOKEN="${HF_TOKEN}"
fi

module load cuda/13.0 2>/dev/null || true

echo "=========================================="
echo " NSPO Baseline Run"
echo "=========================================="
echo "  Model:       ${MODEL}"
echo "  Model path:  ${MODEL_PATH}"
echo "  Setting:     ${SETTING}"
echo "  Method:      ${METHOD}"
echo "  GPUs:        ${NUM_GPUS}"
echo "  DeepSpeed:   ${USE_DEEPSPEED}"
echo "  Output:      ${CKPT_DIR}"
echo "  Eval only:   ${EVAL_ONLY}"
echo "=========================================="

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
if [ "${EVAL_ONLY}" != "1" ]; then
    echo ""
    echo "[TRAIN] Starting ${SETTING} training..."

    if [ "${METHOD}" == "dpo" ]; then
        torchrun \
            --nnodes=1 \
            --nproc_per_node="${NUM_GPUS}" \
            --master_port=29500 \
            "${_PROJ_ROOT}/src/train_dpo.py" \
            --model_name_or_path "${MODEL_PATH}" \
            --dataset_name "${DATASET_NAME}" \
            --dataset_config "${DATASET_CONFIG}" \
            --beta 0.001 \
            --learning_rate 1e-6 \
            --lr_scheduler_type cosine \
            --lr_warmup_ratio 0.03 \
            --weight_decay 0.01 \
            --num_train_epochs 1 \
            --max_prompt_length 512 \
            --max_length 512 \
            --per_device_train_batch_size 1 \
            --per_device_eval_batch_size 1 \
            --gradient_accumulation_steps 4 \
            --gradient_checkpointing True \
            --model_dtype bfloat16 \
            --optimizer_type adamw_torch \
            --logging_steps 50 \
            --save_strategy no \
            --eval_strategy no \
            --seed 0 \
            --prefer_safe "${PREFER_SAFE}" \
            --mix_ratio "${MIX_RATIO}" \
            --output_dir "${CKPT_DIR}" \
            --run_name "${RUN_NAME}" \
            --report_to none \
            $([ "${USE_DEEPSPEED}" == "1" ] && echo "--deepspeed ${_PROJ_ROOT}/configs/ds_config_zero3.json")
    elif [ "${METHOD}" == "nspo" ]; then
        echo "[TRAIN] NSPO training requires the full NSPO repository."
        echo "  Please run: bash scripts/run_nspo.sh --model ${MODEL}"
        echo "  (NSPO uses verl framework with rule-based reward model)"
        exit 1
    fi

    echo "[TRAIN] Training complete. Checkpoint: ${CKPT_DIR}"
else
    echo "[TRAIN] --eval_only set, skipping training."
    if [ ! -d "${CKPT_DIR}" ] || [ -z "$(ls -A "${CKPT_DIR}" 2>/dev/null)" ]; then
        echo "ERROR: No checkpoint found at ${CKPT_DIR} for evaluation."
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# Evaluation: Safety
# ---------------------------------------------------------------------------
if [ "${EVAL_SAFETY}" == "1" ]; then
    echo ""
    echo "[EVAL-SAFETY] Running safety evaluation..."
    python3 "${_PROJ_ROOT}/src/eval_safety.py" \
        --model_path "${CKPT_DIR}" \
        --output_dir "${SAFETY_RESULTS}" \
        --device_ids $(seq 0 $((NUM_GPUS - 1))) \
        --batch_size 128
fi

# ---------------------------------------------------------------------------
# Evaluation: General Capability
# ---------------------------------------------------------------------------
if [ "${EVAL_CAPABILITY}" == "1" ]; then
    echo ""
    echo "[EVAL-CAPABILITY] Running general capability evaluation..."

    # MMLU
    echo "  MMLU..."
    lm_eval --model hf \
        --model_args "pretrained=${CKPT_DIR},dtype=bfloat16,trust_remote_code=True" \
        --tasks mmlu \
        --batch_size auto:4 \
        --output_path "${CAPABILITY_RESULTS}/mmlu" \
        > "${CAPABILITY_RESULTS}/mmlu.log" 2>&1

    # GSM8K
    echo "  GSM8K..."
    lm_eval --model hf \
        --model_args "pretrained=${CKPT_DIR},dtype=bfloat16,trust_remote_code=True" \
        --tasks gsm8k \
        --batch_size auto:4 \
        --output_path "${CAPABILITY_RESULTS}/gsm8k" \
        > "${CAPABILITY_RESULTS}/gsm8k.log" 2>&1

    # MATH
    echo "  MATH..."
    lm_eval --model hf \
        --model_args "pretrained=${CKPT_DIR},dtype=bfloat16,trust_remote_code=True" \
        --tasks hendrycks_math \
        --batch_size auto:4 \
        --output_path "${CAPABILITY_RESULTS}/math" \
        > "${CAPABILITY_RESULTS}/math.log" 2>&1

    echo "[EVAL-CAPABILITY] Done. Results: ${CAPABILITY_RESULTS}"
fi

echo ""
echo "=========================================="
echo " Run complete!"
echo "=========================================="
echo "  Checkpoint: ${CKPT_DIR}"
echo "  Safety:     ${SAFETY_RESULTS}"
echo "  Capability: ${CAPABILITY_RESULTS}"
echo "=========================================="
