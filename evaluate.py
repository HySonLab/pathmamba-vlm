"""
HistoVLM evaluation on SlideBench CSVs and WSI-Bench JSONL files.

Follows SlideChat's evaluation approach: plain HuggingFace generation,
no vLLM. See ref_repo/SlideChat/xtuner/tools/test_full.py.

Usage:
  # config is auto-discovered from the experiment dir next to the checkpoint:
  python evaluate.py \
    --checkpoint work_dirs/stage1/<exp_name>/model.pt \
    --test_csv Data/SlideBench-Caption-TCGA.csv \
    --feat_dir /mnt/Data_main/HistoVLM_Data/tcga_tiles/wsi_feats/Data_main \
    --output_csv results/caption_tcga.csv

  # override the config explicitly if needed:
  python evaluate.py \
    --checkpoint work_dirs/stage1/<exp_name>/model.pt \
    --config configs/stage1_caption.yaml \
    ...

  # WSI-Bench JSONL (open-ended, pass --task caption):
  python evaluate.py \
    --checkpoint ... \
    --test_csv Data/WSI-Bench-test.jsonl \
    --feat_dir /path/to/wsi_feats/Data_main \
    --output_csv results/exp_wsibench.csv \
    --task caption

SlideBench CSV format:
  ID, Slide, Tumor, Question, Answer

WSI-Bench JSONL format:
  {"question_id": ..., "image": "TCGA-BRCA/SLIDE.pt", "question": ..., "T-answer": ..., "metadata": ...}
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import nltk
import pandas as pd
import torch
import yaml
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer
from tqdm import tqdm

from histovlm.profiling import ThroughputMonitor

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# ---------------------------------------------------------------------------
# WSI-Bench JSONL loader
# ---------------------------------------------------------------------------

# Data_main has a directory name typo: TGCT is stored as TCGT.
# The alias map lets find_feature_file retry with the alternate spelling.
_TUMOR_DIR_ALIASES: dict[str, str] = {"TGCT": "TCGT", "TCGT": "TGCT"}


def load_jsonl_as_df(path: str) -> pd.DataFrame:
    """Load a WSI-Bench JSONL file into a DataFrame compatible with evaluate.py.

    Input JSONL fields:
      question_id, image (e.g. "TCGA-BRCA/SLIDE.UUID.pt"), question, T-answer, metadata

    Output columns:
      question_id, Slide, Tumor, Task, Question, Answer
    """
    records = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            img = r["image"]  # e.g. "TCGA-BRCA/TCGA-BH-A18U-01Z-00-DX1.UUID.pt"
            parts = img.split("/", 1)
            tumor_dir = parts[0]  # "TCGA-BRCA"
            stem = parts[1].rsplit(".pt", 1)[0]  # strip .pt
            slide_id = stem.split(".")[0]  # drop UUID portion
            tumor = tumor_dir.removeprefix("TCGA-")  # "BRCA"
            records.append(
                {
                    "question_id": r["question_id"],
                    "Slide": slide_id,
                    "Tumor": tumor,
                    "Task": r["metadata"],
                    "Question": r["question"],
                    "Answer": r["T-answer"],
                }
            )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _find_config(checkpoint: str) -> str:
    """Look for config.yaml in the same directory as the checkpoint."""
    candidate = os.path.join(
        os.path.dirname(os.path.abspath(checkpoint)), "config.yaml"
    )
    if not os.path.isfile(candidate):
        raise FileNotFoundError(
            f"No config.yaml found next to {checkpoint!r}.\n"
            "Pass --config explicitly, or use a checkpoint from a train.py experiment dir."
        )
    return candidate


def parse_args():
    p = argparse.ArgumentParser(description="HistoVLM evaluation on SlideBench")
    p.add_argument(
        "--checkpoint",
        required=True,
        help="Path to model.pt. config.yaml is auto-discovered from the same directory.",
    )
    p.add_argument(
        "--config",
        default=None,
        help="Training YAML config. Inferred from the checkpoint directory if omitted.",
    )
    p.add_argument("--test_csv", required=True, help="SlideBench evaluation CSV")
    p.add_argument(
        "--feat_dir", required=True, help="Directory containing WSI feature files"
    )
    p.add_argument("--output_csv", required=True, help="Output CSV with predictions")
    p.add_argument(
        "--feat_ext", default=".csv", help="Feature file extension (.csv or .h5)"
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Number of slides to process per forward pass (aggregator + LLM generation)",
    )
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--task",
        choices=["caption", "vqa", "auto"],
        default="auto",
        help="Metric mode: caption (BLEU/ROUGE), vqa (exact-match), auto (detect from answer length)",
    )
    p.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of parallel eval processes for data sharding (one process per GPU). "
        "Each process handles 1/num_shards of the dataset. "
        "Does NOT control vLLM tensor parallelism — use --tensor_parallel_size for that.",
    )
    p.add_argument(
        "--shard_id",
        type=int,
        default=0,
        help="Index of this shard (0-based). Use with --num_shards.",
    )
    p.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=1,
        help="Number of GPUs for vLLM tensor parallelism within a single eval process. "
        "Independent of --num_shards (data sharding).",
    )
    p.add_argument(
        "--sample_num",
        type=int,
        default=None,
        help="Max patches per WSI. Default: None (use all patches). "
        "Set to an integer to uniformly subsample when slides have too many patches.",
    )
    p.add_argument(
        "--runner",
        choices=["vllm", "hf"],
        default="vllm",
        help="Generation backend. 'hf' uses HuggingFace generation even when vLLM is installed.",
    )
    p.add_argument(
        "--kmeans_input",
        choices=["auto", "coords", "features"],
        default=None,
        help="Override the aggregator's kmeans_input setting. Lets you evaluate a model "
        "trained with one grouping strategy using a different one at inference time. "
        "Defaults to the value in the training config.",
    )
    p.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory vLLM may use (default 0.9). Lower this if other processes "
        "are already occupying GPU memory.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Feature file resolution
# ---------------------------------------------------------------------------


def build_feat_index(feat_dir: str, ext: str) -> dict[str, str]:
    """Walk feat_dir once → {stem: absolute_path}.  O(1) lookups afterwards."""
    index: dict[str, str] = {}
    for p in Path(feat_dir).rglob(f"*{ext}"):
        index[p.stem] = str(p)
    print(f"Indexed {len(index)} feature files in {feat_dir}")
    return index


def find_feature_file(
    slide_id: str,
    tumor: str | None,
    feat_dir: str,
    ext: str,
    index: dict[str, str],
) -> str:
    # 1. Use Tumor column to build direct path when available.
    #    Also retry with the alias (e.g. TGCT↔TCGT directory name typo in Data_main).
    if tumor:
        direct = os.path.join(feat_dir, tumor, slide_id + ext)
        if os.path.isfile(direct):
            return direct
        alias = _TUMOR_DIR_ALIASES.get(tumor)
        if alias:
            aliased = os.path.join(feat_dir, alias, slide_id + ext)
            if os.path.isfile(aliased):
                return aliased

    # 2. Flat lookup
    flat = os.path.join(feat_dir, slide_id + ext)
    if os.path.isfile(flat):
        return flat

    # 3. Pre-built index (handles arbitrary subdirectory layout)
    if slide_id in index:
        return index[slide_id]

    raise FileNotFoundError(
        f"Feature file not found for slide_id={slide_id!r} in {feat_dir}"
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

_CAPTION_ANSWER_LEN_THRESHOLD = 80  # words; above this → treat as caption


def _detect_task(df: pd.DataFrame, answer_col: str) -> str:
    avg_len = df[answer_col].astype(str).str.split().str.len().mean()
    return "caption" if avg_len > _CAPTION_ANSWER_LEN_THRESHOLD else "vqa"


def compute_metrics(
    refs: list[str],
    hyps: list[str],
    task: str,
) -> dict[str, float]:
    if task == "vqa":
        correct = sum(
            str(r).strip().lower() == str(h).strip().lower() for r, h in zip(refs, hyps)
        )
        return {"exact_match": correct / len(refs)}

    # Caption: BLEU-1, BLEU-4, ROUGE-1 F, ROUGE-L F
    smooth = SmoothingFunction().method1
    tokenized_refs = [[str(r).split()] for r in refs]
    tokenized_hyps = [str(h).split() for h in hyps]

    bleu1 = corpus_bleu(
        tokenized_refs, tokenized_hyps, weights=(1, 0, 0, 0), smoothing_function=smooth
    )
    bleu2 = corpus_bleu(
        tokenized_refs,
        tokenized_hyps,
        weights=(0.5, 0.5, 0, 0),
        smoothing_function=smooth,
    )
    bleu3 = corpus_bleu(
        tokenized_refs,
        tokenized_hyps,
        weights=(1 / 3, 1 / 3, 1 / 3, 0),
        smoothing_function=smooth,
    )
    bleu4 = corpus_bleu(
        tokenized_refs,
        tokenized_hyps,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smooth,
    )

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rouge_scores = [scorer.score(r, h) for r, h in zip(refs, hyps)]
    rouge1 = sum(s["rouge1"].fmeasure for s in rouge_scores) / len(rouge_scores)
    rougeL = sum(s["rougeL"].fmeasure for s in rouge_scores) / len(rouge_scores)

    return {
        "BLEU-1": bleu1,
        "BLEU-2": bleu2,
        "BLEU-3": bleu3,
        "BLEU-4": bleu4,
        "ROUGE-1": rouge1,
        "ROUGE-L": rougeL,
    }


# ---------------------------------------------------------------------------
# OOM-safe prediction (batch with single-slide fallback)
# ---------------------------------------------------------------------------


def _predict_single(
    runner,
    feat_path: str,
    slide_id: str,
    question: str,
    sample_num: int | None = None,
    max_retries: int = 3,
) -> str:
    """Single-slide inference with retry on OOM."""
    for attempt in range(max_retries):
        try:
            pred = runner.predict_from_features(
                feat_path=feat_path, prompt=question, sample_num=sample_num
            )
            torch.cuda.empty_cache()
            return pred
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            tqdm.write(
                f"[OOM] slide={slide_id} — retrying (attempt {attempt + 1}/{max_retries})"
            )
        except Exception as e:
            tqdm.write(f"[ERROR] slide={slide_id}: {e}")
            torch.cuda.empty_cache()
            return ""
    tqdm.write(f"[ERROR] slide={slide_id}: OOM after {max_retries} retries — skipping")
    return ""


def _predict_batch(
    runner,
    feat_index: dict[str, str],
    slide_ids: list[str],
    tumors: list[str | None],
    questions: list[str],
    feat_dir: str,
    feat_ext: str,
    sample_num: int | None = None,
) -> list[str]:
    """
    Batch inference with automatic fallback on OOM.

    Strategy: try full batch → on OOM drop to single-slide inference.
    Missing feature files get "".
    """
    feat_paths: list[str | None] = []
    for slide_id, tumor in zip(slide_ids, tumors):
        try:
            feat_paths.append(
                find_feature_file(slide_id, tumor, feat_dir, feat_ext, feat_index)
            )
        except FileNotFoundError as e:
            tqdm.write(f"[ERROR] slide={slide_id}: {e}")
            feat_paths.append(None)

    valid_indices = [i for i, p in enumerate(feat_paths) if p is not None]
    if not valid_indices:
        return [""] * len(slide_ids)

    valid_paths = [feat_paths[i] for i in valid_indices]
    valid_questions = [questions[i] for i in valid_indices]
    valid_ids = [slide_ids[i] for i in valid_indices]

    results = [""] * len(slide_ids)

    try:
        preds = runner.predict_batch_from_features(
            valid_paths, valid_questions, sample_num=sample_num
        )
        torch.cuda.empty_cache()
        for i, pred in zip(valid_indices, preds):
            results[i] = pred
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        tqdm.write(
            f"[OOM] batch_size={len(valid_paths)} — falling back to single-slide inference"
        )
        for i, (path, question, slide_id) in enumerate(
            zip(valid_paths, valid_questions, valid_ids)
        ):
            results[valid_indices[i]] = _predict_single(
                runner, path, slide_id, question, sample_num
            )
    except Exception as e:
        tqdm.write(f"[ERROR] batch failed: {e}")
        torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    if args.config is None:
        args.config = _find_config(args.checkpoint)
        print(f"[evaluate] Config auto-discovered: {args.config}")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Override kmeans_input if specified on CLI
    if args.kmeans_input is not None:
        config.setdefault("model", {}).setdefault("aggregator", {})[
            "kmeans_input"
        ] = args.kmeans_input
        print(f"[evaluate] kmeans_input override: {args.kmeans_input}")

    # ------------------------------------------------------------------ #
    # W&B
    # ------------------------------------------------------------------ #
    use_wandb = _WANDB_AVAILABLE
    if use_wandb:
        _ckpt = Path(args.checkpoint).resolve()
        # Experiment dir is the parent, unless the checkpoint lives inside a
        # checkpoint-NNN subdirectory (DeepSpeed / torchrun step save), in which
        # case the grandparent is the actual experiment directory.
        if _ckpt.parent.name.startswith("checkpoint-"):
            _exp_name = _ckpt.parent.parent.name
        else:
            _exp_name = _ckpt.parent.name
        _benchmark = Path(args.test_csv).stem
        _run_name = f"evaluate_{_exp_name}_{_benchmark}"
        wandb.init(
            project="histovlm",
            name=_run_name,
            config={
                "checkpoint": args.checkpoint,
                "test_csv": args.test_csv,
                "task": args.task,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "batch_size": args.batch_size,
                **config,
            },
        )
        print(f"[evaluate] W&B run : {wandb.run.url}")
    else:
        print("[evaluate] WARNING: wandb is not installed — skipping W&B logging.")

    model_cfg = config["model"]
    dtype_str = model_cfg["llm"].get("torch_dtype", "bf16")
    dtype_map = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
    dtype = dtype_map.get(dtype_str, dtype_str)

    from histovlm.inference import HFRunner, VLLMRunner

    if args.runner == "hf":
        runner = HFRunner(
            llm_name_or_path=model_cfg["llm"]["name_or_path"],
            aggregator_cfg=model_cfg["aggregator"],
            projector_cfg=model_cfg["projector"],
            aggregator_ckpt=args.checkpoint,
            device=args.device,
            dtype=dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            lora_cfg=config.get("lora"),
        )
    else:
        runner = VLLMRunner(
            llm_name_or_path=model_cfg["llm"]["name_or_path"],
            aggregator_cfg=model_cfg["aggregator"],
            projector_cfg=model_cfg["projector"],
            aggregator_ckpt=args.checkpoint,
            device=args.device,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            cpu_offload=False,
            lora_cfg=config.get("lora"),
            runner_backend=args.runner,
        )

    is_jsonl = args.test_csv.endswith(".jsonl")
    if is_jsonl:
        df = load_jsonl_as_df(args.test_csv)
        print(f"Loaded {len(df)} samples from {args.test_csv} (WSI-Bench JSONL)")
    else:
        df = pd.read_csv(args.test_csv)
        print(f"Loaded {len(df)} samples from {args.test_csv}")

    # Shard the dataset across parallel processes (one per GPU)
    if args.num_shards > 1:
        df = df.iloc[args.shard_id :: args.num_shards].reset_index(drop=True)
        print(f"Shard {args.shard_id}/{args.num_shards}: {len(df)} slides")

    # Detect column names
    slide_col = next((c for c in df.columns if c.lower() == "slide"), None) or next(
        (c for c in df.columns if "slide" in c.lower()), df.columns[0]
    )
    tumor_col = next((c for c in df.columns if c.lower() == "tumor"), None)
    question_col = next((c for c in df.columns if "question" in c.lower()), None)
    answer_col = next((c for c in df.columns if "answer" in c.lower()), None)

    # Build feature index once
    feat_index = build_feat_index(args.feat_dir, args.feat_ext)

    # Resolve task
    task = args.task
    if task == "auto":
        if is_jsonl:
            # WSI-Bench has free-text answers; always use generation metrics.
            task = "caption"
        elif answer_col and len(df) > 0:
            task = _detect_task(df, answer_col)
        else:
            task = "caption"
    print(f"Evaluation task: {task}")

    # Crash-safe: resume from partial output if it exists.
    # Only rows with a non-empty prediction count as done — empty/NaN rows are
    # retried so a crashed eval can always resume correctly.
    out_path = os.path.abspath(args.output_csv)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    row_id_col = next(
        (c for c in df.columns if c.lower() in ("id", "question_id")), None
    )
    done_ids: set[str] = set()
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
        done_df = pd.read_csv(out_path)
        if "prediction" in done_df.columns:
            # Keep only rows that have an actual prediction (not empty / NaN)
            done_df = done_df[
                done_df["prediction"].notna()
                & (done_df["prediction"].astype(str).str.strip() != "")
            ]
            if row_id_col and row_id_col in done_df.columns:
                done_ids = set(done_df[row_id_col].astype(str))
                print(f"Resuming — {len(done_ids)} rows already predicted")
                df = df[~df[row_id_col].astype(str).isin(done_ids)].reset_index(
                    drop=True
                )
            else:
                done_ids = set(done_df[slide_col].astype(str))
                print(f"Resuming — {len(done_ids)} slides already predicted")
                df = df[~df[slide_col].astype(str).isin(done_ids)].reset_index(
                    drop=True
                )

    batch_size = args.batch_size
    predictions: list[dict] = []
    indices = list(range(len(df)))
    total_batches = (len(df) + batch_size - 1) // batch_size

    # Throughput monitor for inference
    inference_monitor = ThroughputMonitor(flops_per_sample=0.0, mode="inference")

    with tqdm(total=len(df), desc="Evaluating", unit="slide") as pbar:
        for batch_num, batch_start in enumerate(range(0, len(df), batch_size), 1):
            batch_idx = indices[batch_start : batch_start + batch_size]
            batch_rows = [df.iloc[i] for i in batch_idx]

            slide_ids = [str(r[slide_col]) for r in batch_rows]
            tumors = [
                str(r[tumor_col]) if tumor_col and pd.notna(r[tumor_col]) else None
                for r in batch_rows
            ]
            questions = []
            for r in batch_rows:
                if question_col:
                    q = str(r[question_col])
                    opts = [
                        f"{letter}. {r[letter]}"
                        for letter in ("A", "B", "C", "D")
                        if letter in r.index and pd.notna(r[letter])
                    ]
                    if opts:
                        q = (
                            q
                            + "\n"
                            + "\n".join(opts)
                            + "\nAnswer with the option letter only (A, B, C, or D)."
                        )
                    questions.append(q)
                else:
                    questions.append("Describe this whole-slide image.")

            pbar.set_postfix(
                batch=f"{batch_num}/{total_batches}",
                slide=slide_ids[0][:30] if slide_ids else "",
            )

            t0 = time.perf_counter()
            preds = _predict_batch(
                runner,
                feat_index,
                slide_ids,
                tumors,
                questions,
                args.feat_dir,
                args.feat_ext,
                args.sample_num,
            )
            inference_monitor.record_step(len(batch_rows), time.perf_counter() - t0)

            for row, pred in zip(batch_rows, preds):
                predictions.append({**row.to_dict(), "prediction": pred})

            pbar.update(len(batch_rows))

            # Flush after every batch to survive crashes
            _flush(
                out_path,
                predictions,
                done_ids,
                row_id_col or slide_col,
                df.columns.tolist(),
            )

    _flush(
        out_path, predictions, done_ids, row_id_col or slide_col, df.columns.tolist()
    )
    print(f"\nSaved predictions → {out_path}")

    # Print inference throughput summary
    inference_monitor.log_summary()
    if use_wandb:
        wandb.log(inference_monitor.summary())

    # Metrics
    full_df = pd.read_csv(out_path)
    if answer_col and "prediction" in full_df.columns:
        valid = full_df[full_df["prediction"].astype(str).str.strip() != ""]
        refs = valid[answer_col].astype(str).tolist()
        hyps = valid["prediction"].astype(str).tolist()

        metrics = compute_metrics(refs, hyps, task)
        print("\n=== Results ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        if use_wandb:
            wandb.log({f"eval/{k}": v for k, v in metrics.items()})

    if use_wandb:
        wandb.finish()


def _flush(
    out_path: str,
    new_rows: list[dict],
    done_ids: set[str],
    key_col: str,
    orig_cols: list[str],
) -> None:
    """Merge new predictions with any previously saved rows and write to disk."""
    new_df = pd.DataFrame(new_rows)
    if os.path.isfile(out_path) and done_ids and os.path.getsize(out_path) > 0:
        prev_df = pd.read_csv(out_path)
        # Keep only the original checkpoint rows (done_ids), then append all new rows.
        # Without this filter, prev_df grows each flush (it already contains earlier
        # versions of new_rows), causing quadratic row duplication.
        if key_col in prev_df.columns:
            prev_df = prev_df[prev_df[key_col].astype(str).isin(done_ids)]
        combined = pd.concat([prev_df, new_df], ignore_index=True)
    else:
        combined = new_df
    cols = orig_cols + ["prediction"]
    combined[[c for c in cols if c in combined.columns]].to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
