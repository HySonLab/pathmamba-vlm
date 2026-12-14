#!/usr/bin/env bash
set -euo pipefail

# Stage 2 evaluation on SlideBench-VQA and WSI-Bench.
#
# Usage:
#   bash scripts/eval_stage2.sh <model.pt> [tcga|bcnb|wsibench|wsibench-report] [extra evaluate.py args]
#
# The optional dataset argument selects which benchmark to run (default: tcga).
# Anything starting with '-' in the 2nd position is treated as an extra arg, so
# old-style invocations keep working unchanged.
#
# Examples:
#   # TCGA (default): vLLM if installed, falls back to HF (LoRA merged in memory)
#   bash scripts/eval_stage2.sh work_dirs/stage2/<exp>/best_model.pt
#
#   # BCNB benchmark
#   bash scripts/eval_stage2.sh work_dirs/stage2/<exp>/best_model.pt bcnb
#
#   # WSI-Bench full test set (2 838 open-ended records, 527 slides, 13 task types)
#   bash scripts/eval_stage2.sh work_dirs/stage2/<exp>/best_model.pt wsibench
#
#   # WSI-Bench Report-only subset (208 slides, faster)
#   bash scripts/eval_stage2.sh work_dirs/stage2/<exp>/best_model.pt wsibench-report
#
#   # Force HuggingFace generation (dataset arg optional)
#   bash scripts/eval_stage2.sh work_dirs/stage2/<exp>/best_model.pt --runner hf
#   bash scripts/eval_stage2.sh work_dirs/stage2/<exp>/best_model.pt bcnb --runner hf
#
#   # vLLM with 2-GPU tensor parallelism
#   bash scripts/eval_stage2.sh work_dirs/stage2/<exp>/best_model.pt tcga \
#       --runner vllm --tensor_parallel_size 2
#
# Note: the checkpoint must contain llm.* LoRA adapter keys alongside
#       aggregator.* and projector.* weights. These are produced automatically
#       by train_stage2.sh and train_stage2_ds.sh. The runner merges LoRA into
#       the base LLM and caches the result in a persistent directory next to
#       the checkpoint (e.g. work_dirs/stage2/<exp>/.merged_llm_best_model/).
#       Subsequent runs reuse the cached merge automatically — no separate
#       merge step required. The cache is invalidated when the checkpoint
#       file changes (mtime + size check).
#
# WSI-Bench notes:
#   - Uses open-ended free-text answers; metrics are BLEU/ROUGE (not exact-match).
#   - Feature files live in Data_main (same directory as TCGA).
#   - max_new_tokens is kept at 512 (consistent with other benchmarks).
#   - The TGCT/TCGT directory typo in Data_main is handled automatically by evaluate.py.

CKPT="${1:?Usage: eval_stage2.sh <model.pt> [tcga|bcnb] [extra evaluate.py args]}"

# Resolve the optional dataset arg. If $2 is missing or starts with '-', it is
# not a dataset selector — default to tcga and pass everything from $2 onward
# through to evaluate.py.
DATASET="tcga"
EXTRA_ARGS=("${@:2}")
if [[ $# -ge 2 && "${2}" != -* ]]; then
  DATASET="${2}"
  EXTRA_ARGS=("${@:3}")
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

EXP_NAME="$(basename "$(dirname "$(realpath "$CKPT")")")"

# Per-dataset configuration: test data file, feature directory, output suffix, task mode.
case "$DATASET" in
  tcga)
    TEST_CSV="$PROJECT_ROOT/Data/SlideBench-VQA-TCGA.csv"
    FEAT_DIR="/mnt/Data_main/HistoVLM_Data/tcga_tiles/wsi_feats/Data_main"
    OUTPUT_CSV="$PROJECT_ROOT/results_2/${EXP_NAME}_vqa_tcga.csv"
    TASK_FLAG="--task vqa"
    ;;
  bcnb)
    TEST_CSV="$PROJECT_ROOT/Data/SlideBench-VQA-BCNB.csv"
    FEAT_DIR="/mnt/Data_main/HistoVLM_Data/SlideChat/Feat/BCNB_patch_feat"
    OUTPUT_CSV="$PROJECT_ROOT/results_2/${EXP_NAME}_vqa_bcnb.csv"
    TASK_FLAG="--task vqa"
    ;;
  wsibench)
    # Open-ended free-text benchmark; BLEU/ROUGE metrics.
    TEST_CSV="$PROJECT_ROOT/Data/WSI-Bench-test.jsonl"
    FEAT_DIR="/mnt/Data_main/HistoVLM_Data/tcga_tiles/wsi_feats/Data_main"
    OUTPUT_CSV="$PROJECT_ROOT/results_2/${EXP_NAME}_wsibench.csv"
    TASK_FLAG="--task caption"
    ;;
  wsibench-report)
    # Report-only subset (208 slides); faster evaluation run.
    TEST_CSV="$PROJECT_ROOT/Data/WSI-Bench-Report-only.jsonl"
    FEAT_DIR="/mnt/Data_main/HistoVLM_Data/tcga_tiles/wsi_feats/Data_main"
    OUTPUT_CSV="$PROJECT_ROOT/results_2/${EXP_NAME}_wsibench_report.csv"
    TASK_FLAG="--task caption"
    ;;
  *)
    echo "Unknown dataset: '${DATASET}'. Expected 'tcga', 'bcnb', 'wsibench', or 'wsibench-report'." >&2
    exit 1
    ;;
esac

export CUDA_VISIBLE_DEVICES=0,1
export NCCL_TIMEOUT=3600

# Prepend venv NVIDIA library paths so vllm's C extension finds libcudart.so.13 etc.
_NVIDIA_LIBS=$(find "$PROJECT_ROOT/.venv/lib/python3.12/site-packages/nvidia" \
    -maxdepth 2 -name "lib" -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${_NVIDIA_LIBS}${LD_LIBRARY_PATH:-}"

# shellcheck disable=SC2086  # TASK_FLAG is intentionally word-split
"python" "$PROJECT_ROOT/evaluate.py" \
  --checkpoint     "$CKPT" \
  --test_csv       "$TEST_CSV" \
  --feat_dir       "$FEAT_DIR" \
  --output_csv     "$OUTPUT_CSV" \
  --feat_ext       ".csv" \
  --batch_size     1 \
  --max_new_tokens 512 \
  --kmeans_input "features" \
  --temperature    0.0 \
  $TASK_FLAG \
  --device         cuda:0 \
  --runner                  hf \
  --gpu_memory_utilization  0.85 \
  "${EXTRA_ARGS[@]}"

# ── Detailed score breakdown ─────────────────────────────────────────────
# Route to the correct scorer based on dataset:
#   wsibench / wsibench-report → score_wsibench.py  (BLEU / ROUGE per task)
#   tcga / bcnb                → score_vqa.py        (accuracy tables)
case "$DATASET" in
  wsibench|wsibench-report)
    "$PROJECT_ROOT/.venv/bin/python" "$PROJECT_ROOT/scripts/score_wsibench.py" \
        "$OUTPUT_CSV" \
        --label "TEST"
    ;;
  *)
    # score_vqa.py delegates to score_results.py, which routes by filename:
    # *_vqa_tcga.csv → TCGA paper tables, *_vqa_bcnb.csv → BCNB overall + per-task tables.
    "$PROJECT_ROOT/.venv/bin/python" "$PROJECT_ROOT/scripts/score_vqa.py" \
        "$OUTPUT_CSV" \
        --label "TEST"
    ;;
esac
