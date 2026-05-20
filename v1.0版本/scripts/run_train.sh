#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=../.cache/huggingface
export TRANSFORMERS_CACHE=../.cache/huggingface
export TORCH_HOME=../.cache/torch
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

# 必须在 my_solution 目录下运行
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_PATH=${1:-configs/v1_enhanced_audio.yaml}
NPROC=${2:-4}
CONFIG_PATH="${CONFIG_PATH//$'\r'/}"
NPROC="${NPROC//$'\r'/}"

cd "$SCRIPT_DIR"
torchrun --nproc_per_node="${NPROC}" -m src.train --config "${CONFIG_PATH}"
