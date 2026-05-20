#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash scripts/run_infer.sh <checkpoint_path> <output_pred_csv> <test_root> [config_path]"
  exit 1
fi

export HF_HOME=../.cache/huggingface
export TRANSFORMERS_CACHE=../.cache/huggingface
export TORCH_HOME=../.cache/torch
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CKPT_PATH=$1
OUT_CSV=$2
TEST_ROOT=$3
CONFIG_PATH=${4:-configs/v1_enhanced_audio.yaml}
CKPT_PATH="${CKPT_PATH//$'\r'/}"
OUT_CSV="${OUT_CSV//$'\r'/}"
TEST_ROOT="${TEST_ROOT//$'\r'/}"
CONFIG_PATH="${CONFIG_PATH//$'\r'/}"

cd "$SCRIPT_DIR"
python -m src.infer_test --config "${CONFIG_PATH}" --checkpoint "${CKPT_PATH}" --test_root "${TEST_ROOT}" --output_csv "${OUT_CSV}"
