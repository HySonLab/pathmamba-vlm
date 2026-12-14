#!/usr/bin/env bash
set -euo pipefail

# Phase 2 — SFT with LoRA.
# Usage: bash scripts/train_stage2.sh <stage1_model.pt> [extra train.py args]

STAGE1_CKPT="${1:?Usage: train_stage2.sh <stage1_model.pt>}"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_TIMEOUT=3600
export PYTORCH_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_stage2_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

"$SCRIPT_DIR/../.venv/bin/torchrun" \
  --nproc_per_node=4 \
  --master_port=29501 \
  "$PROJECT_ROOT/train.py" \
  --config "$PROJECT_ROOT/configs/stage2_sft.yaml" \
  --pretrained_pth "$STAGE1_CKPT" \
  --deepspeed_config "$PROJECT_ROOT/configs/deepspeed_zero2.json" \
  "${@:2}"
