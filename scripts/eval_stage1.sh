#!/usr/bin/env bash
set -euo pipefail

# Stage 1 evaluation on SlideBench-Caption-TCGA.
#
# Usage:
#   bash scripts/eval_stage1.sh <model.pt> [extra evaluate.py args]
#
# Examples:
#   # Default: vLLM if installed, falls back to HF
#   bash scripts/eval_stage1.sh work_dirs/stage1/<exp>/best_model.pt
#
#   # Force HuggingFace generation (no vLLM required)
#   bash scripts/eval_stage1.sh work_dirs/stage1/<exp>/best_model.pt --runner hf
#
#   # vLLM with 2-GPU tensor parallelism
#   bash scripts/eval_stage1.sh work_dirs/stage1/<exp>/best_model.pt \
#       --runner vllm --tensor_parallel_size 2

CKPT="${1:?Usage: eval_stage1.sh <model.pt> [extra evaluate.py args]}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

EXP_NAME="$(basename "$(dirname "$(realpath "$CKPT")")")"

export CUDA_VISIBLE_DEVICES=0,1
export NCCL_TIMEOUT=3600
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Prepend venv NVIDIA library paths so vllm's C extension finds libcudart.so.13 etc.
_NVIDIA_LIBS=$(find "$PROJECT_ROOT/.venv/lib/python3.12/site-packages/nvidia" \
    -maxdepth 2 -name "lib" -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${_NVIDIA_LIBS}${LD_LIBRARY_PATH:-}"

"python" "$PROJECT_ROOT/evaluate.py" \
  --checkpoint  "$CKPT" \
  --test_csv    "$PROJECT_ROOT/Data/SlideBench-Caption-TCGA.csv" \
  --feat_dir    "/mnt/Data_main/HistoVLM_Data/tcga_tiles/wsi_feats/Data_main" \
  --output_csv  "$PROJECT_ROOT/results_new/${EXP_NAME}_caption_tcga.csv" \
  --feat_ext    ".csv" \
  --tensor_parallel_size 2 \
  --batch_size  1 \
  --max_new_tokens 512 \
  --temperature    0.0 \
  --task           caption \
  --device         cuda:0 \
  --runner                  hf \
  --gpu_memory_utilization  0.85 \
  "${@:2}"
