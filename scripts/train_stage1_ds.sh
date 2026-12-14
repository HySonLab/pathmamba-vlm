#!/usr/bin/env bash
set -euo pipefail

# Phase 1 — captioning alignment with DeepSpeed ZeRO-3 + CPU offloading
# Freezes LLM; trains aggregator + projector only.
# Adjust CUDA_VISIBLE_DEVICES and nproc_per_node for your hardware.

export CUDA_VISIBLE_DEVICES=2,3
export NCCL_TIMEOUT=3600

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_TORCHRUN="$SCRIPT_DIR/../.venv/bin/torchrun"

LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_stage1_ds_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

"$VENV_TORCHRUN" \
  --nproc_per_node=2 \
  --master_port=29501 \
  "$PROJECT_ROOT/train.py" \
  --config "$PROJECT_ROOT/configs/stage1_caption.yaml" \
  --deepspeed_config "$PROJECT_ROOT/configs/deepspeed_zero2_cpu_offload.json" \
  "$@"
