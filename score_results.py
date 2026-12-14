"""
Compute metrics from existing prediction CSVs — no model needed.

Stage 1 (caption): BLEU-1/2/3/4 + ROUGE-1/L  (files matching *_caption_tcga.csv)
Stage 2 (VQA):     Accuracy overall + per category  (files matching *_vqa_tcga.csv)

All primary VQA tables are filtered to the 10 TCGA benchmark tumors used by
HistoSelect (Act Like a Pathologist) and TCP-LLaVA papers.

Usage:
    # Score all CSVs in results/ (type auto-detected by filename)
    python score_results.py

    # Score specific files (type auto-detected)
    python score_results.py results/my_caption.csv results/my_vqa.csv

    # Mix freely — each file is routed to the right scorer
    python score_results.py results/s1.csv results/s2_vqa_tcga.csv
"""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge import Rouge

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# ── 10 TCGA benchmark tumors used by HistoSelect & TCP-LLaVA papers ──────────

_TCGA_BENCHMARK_TUMORS = [
    "BLCA",
    "BRCA",
    "COAD",
    "GBM",
    "HNSC",
    "LGG",
    "LUAD",
    "LUSC",
    "READ",
    "SKCM",
]


# ── SlideChat narrow-category definitions ─────────────────────────────────────

_SLIDECHAT_MICROSCOPY_SUBCATS = [
    "Tissue Architecture and Arrangement",
    "Tumor Characteristics",
    "Cytomorphological Characteristics",
    "Histopathological Changes",
]

_SLIDECHAT_DIAGNOSIS_SUBCATS = [
    "Disease Detection",
    "Disease Classification",
    "Staging",
    "Grading",
    "Differential Diagnosis",
]

_SLIDECHAT_CLINICAL_SUBCATS = [
    "Treatment Guidance",
    "Biomarker Analysis",
    "Risk Factors",
    "Prognostic Assessment",
]


# ── helpers ──────────────────────────────────────────────────────────────────


def _is_stage1(path: Path) -> bool:
    return "_caption_" in path.name


def _is_stage2(path: Path) -> bool:
    return "_vqa_" in path.name


def _is_wsibench(path: Path) -> bool:
    return "_wsibench" in path.name


def _extract_method_name(filename: str) -> str:
    """Extract a method label from the prediction CSV filename."""
    name = filename
    # Remove extension
    name = re.sub(r"\.csv$", "", name)
    # Remove stage1_ / stage2_ prefix
    name = re.sub(r"^stage[12]_", "", name)
    # Remove _vqa_tcga / _vqa_bcnb suffix (and optional trailing _stage1 / _stage2)
    name = re.sub(r"_vqa_(?:tcga|bcnb)(?:_stage\d+)?$", "", name)
    # Remove trailing tokens/mask info like _20tokens_0.1mask
    name = re.sub(r"_\d+tokens_[\d.]+mask$", "", name)
    return name


# ── Macro-averaged Precision / Recall / F1 ────────────────────────────────────


def _compute_macro_prf(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Compute macro-averaged precision, recall, F1 for multi-class (A/B/C/D).

    For each class c:
      TP_c = # predicted=c AND true=c
      FP_c = # predicted=c AND true!=c
      FN_c = # predicted!=c AND true=c

      Precision_c = TP_c / (TP_c + FP_c)   (0 if denominator=0)
      Recall_c    = TP_c / (TP_c + FN_c)   (0 if denominator=0)

    Macro-P = mean(Precision_c) over all classes present in true labels
    Macro-R = mean(Recall_c) over all classes present in true labels
    Macro-F1 = harmonic mean of Macro-P and Macro-R
    """
    classes = sorted(y_true.unique())
    precisions = []
    recalls = []
    for c in classes:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
    macro_p = np.mean(precisions)
    macro_r = np.mean(recalls)
    macro_f1 = (
        2 * macro_p * macro_r / (macro_p + macro_r) if (macro_p + macro_r) > 0 else 0.0
    )
    return {
        "Macro-P": round(macro_p, 4),
        "Macro-R": round(macro_r, 4),
        "Macro-F1": round(macro_f1, 4),
    }


# ── Stage 1: caption (BLEU / ROUGE) ──────────────────────────────────────────


def _compute_bleu_rouge(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Compute BLEU-1..4 and ROUGE-1/L matching the WSI-LLaVA paper methodology.

    Uses sentence-level BLEU (averaged per sample) with NLTK word tokenization
    and SmoothingFunction.method4, plus the ``rouge`` library — matching the
    official WSI-Bench evaluation script (WSI-LLaVA/NLP_Metric.py).
    """
    smooth = SmoothingFunction().method4

    # Per-sample BLEU (sentence_bleu), averaged across samples.
    total_bleu = [0.0, 0.0, 0.0, 0.0]
    for r, h in zip(refs, hyps):
        ref_tokens = nltk.word_tokenize(str(r))
        hyp_tokens = nltk.word_tokenize(str(h))
        for n in range(1, 5):
            weights = tuple(1.0 / n for _ in range(n)) + tuple(
                0.0 for _ in range(4 - n)
            )
            try:
                score = sentence_bleu(
                    [ref_tokens], hyp_tokens, weights=weights, smoothing_function=smooth
                )
            except Exception:
                score = 0.0
            total_bleu[n - 1] += score
    count = len(refs)
    bleu1 = total_bleu[0] / count
    bleu2 = total_bleu[1] / count
    bleu3 = total_bleu[2] / count
    bleu4 = total_bleu[3] / count

    # ROUGE via the ``rouge`` library (same as WSI-LLaVA/NLP_Metric.py).
    rouge_metric = Rouge()
    total_rouge1 = 0.0
    total_rougeL = 0.0
    valid_rouge_count = 0
    for r, h in zip(refs, hyps):
        try:
            scores = rouge_metric.get_scores(str(h), str(r))[0]
            total_rouge1 += scores["rouge-1"]["f"]
            total_rougeL += scores["rouge-l"]["f"]
            valid_rouge_count += 1
        except (ValueError, ZeroDivisionError):
            pass
    rouge1 = total_rouge1 / valid_rouge_count if valid_rouge_count else 0.0
    rougeL = total_rougeL / valid_rouge_count if valid_rouge_count else 0.0

    return {
        "BLEU-1": bleu1,
        "BLEU-2": bleu2,
        "BLEU-3": bleu3,
        "BLEU-4": bleu4,
        "ROUGE-1": rouge1,
        "ROUGE-L": rougeL,
    }


def score_stage1_csv(path: Path) -> dict | None:
    df = pd.read_csv(path)

    answer_col = next((c for c in df.columns if c.lower() == "answer"), None)
    if answer_col is None:
        print(f"[SKIP] {path.name} — no 'Answer' column")
        return None
    if "prediction" not in df.columns:
        print(f"[SKIP] {path.name} — no 'prediction' column")
        return None

    valid = df[
        df["prediction"].notna() & (df["prediction"].astype(str).str.strip() != "")
    ]
    skipped = len(df) - len(valid)

    refs = valid[answer_col].astype(str).tolist()
    hyps = valid["prediction"].astype(str).tolist()

    metrics = _compute_bleu_rouge(refs, hyps)
    return {"file": path.name, "n": len(valid), "skipped": skipped, **metrics}


# ── WSI-Bench: open-ended BLEU / ROUGE per task ──────────────────────────────

# Canonical task order matching WSI-Bench paper conventions.
_WSIBENCH_TASKS = [
    "Report",
    "Caption",
    "Morphology",
    "Feature",
    "Classification",
    "Grade",
    "Stage",
    "Subtype",
    "Prognosis",
    "Treatment",
    "cellular",
    "infiltration",
    "tissue",
]


def score_wsibench_csv(path: Path) -> dict | None:
    """Compute overall + per-task BLEU/ROUGE from a WSI-Bench prediction CSV."""
    df = pd.read_csv(path)

    if "prediction" not in df.columns:
        print(f"[SKIP] {path.name} — no 'prediction' column")
        return None
    answer_col = next((c for c in df.columns if c.lower() == "answer"), None)
    if answer_col is None:
        print(f"[SKIP] {path.name} — no 'Answer' column")
        return None

    valid = df[
        df["prediction"].notna() & (df["prediction"].astype(str).str.strip() != "")
    ]
    skipped = len(df) - len(valid)

    refs = valid[answer_col].astype(str).tolist()
    hyps = valid["prediction"].astype(str).tolist()

    overall = _compute_bleu_rouge(refs, hyps)

    per_task: dict[str, dict[str, float]] = {}
    if "Task" in valid.columns:
        for task, grp in valid.groupby("Task"):
            per_task[str(task)] = _compute_bleu_rouge(
                grp[answer_col].astype(str).tolist(),
                grp["prediction"].astype(str).tolist(),
            )

    return {
        "file": path.name,
        "n": len(valid),
        "skipped": skipped,
        "overall": overall,
        "per_task": per_task,
    }


def _print_wsibench_table(rows: list[dict]) -> None:
    """Print WSI-Bench BLEU/ROUGE table with per-task breakdown."""
    rows = sorted(rows, key=lambda r: -r["overall"]["BLEU-1"])

    metric_cols = ["BLEU-1", "BLEU-4", "ROUGE-1", "ROUGE-L"]

    for row in rows:
        method = _extract_method_name(row["file"])
        print(f"\nWSI-Bench  [{method}]  n={row['n']}  skipped={row['skipped']}")

        task_col = "Task"
        header_cols = [task_col] + metric_cols

        table_rows: list[dict[str, str]] = []

        o = row["overall"]
        table_rows.append(
            {task_col: "OVERALL"} | {m: f"{o[m]:.4f}" for m in metric_cols}
        )

        per_task = row.get("per_task", {})
        ordered = [t for t in _WSIBENCH_TASKS if t in per_task]
        ordered += sorted(t for t in per_task if t not in _WSIBENCH_TASKS)
        for task in ordered:
            m = per_task[task]
            table_rows.append(
                {task_col: task} | {mc: f"{m[mc]:.4f}" for mc in metric_cols}
            )

        _print_table(
            "WSI-Bench open-ended evaluation. BLEU / ROUGE scores.",
            "Metrics computed with sentence BLEU (smoothed, method4) and ROUGE-L F1.",
            header_cols,
            table_rows,
        )


def _print_stage1_table(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (-r["BLEU-1"], -r["ROUGE-1"]))

    cols = ["file", "n", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-1", "ROUGE-L"]
    headers = {
        "file": "File",
        "n": "N",
        "BLEU-1": "BLEU-1",
        "BLEU-2": "BLEU-2",
        "BLEU-3": "BLEU-3",
        "BLEU-4": "BLEU-4",
        "ROUGE-1": "ROUGE-1",
        "ROUGE-L": "ROUGE-L",
    }
    metric_cols = {"BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-1", "ROUGE-L"}

    def fmt(col, val):
        return f"{val:.4f}" if col in metric_cols else str(val)

    col_widths = {col: len(headers[col]) for col in cols}
    for row in rows:
        for col in cols:
            col_widths[col] = max(col_widths[col], len(fmt(col, row[col])))

    sep = "+-" + "-+-".join("-" * col_widths[c] for c in cols) + "-+"
    print(sep)
    print("| " + " | ".join(headers[c].ljust(col_widths[c]) for c in cols) + " |")
    print(sep)
    for row in rows:
        print(
            "| " + " | ".join(fmt(c, row[c]).ljust(col_widths[c]) for c in cols) + " |"
        )
    print(sep)


# ── Stage 2: VQA (accuracy + macro-P/R/F1) ────────────────────────────────────


def score_stage2_csv(path: Path) -> dict | None:
    df = pd.read_csv(path)

    if "prediction" not in df.columns:
        print(f"[SKIP] {path.name} — no 'prediction' column")
        return None
    answer_col = next((c for c in df.columns if c.lower() == "answer"), None)
    if answer_col is None:
        print(f"[SKIP] {path.name} — no 'Answer' column")
        return None

    df["pred_label"] = df["prediction"].astype(str).str.extract(r"([A-D])")
    df["correct"] = df["pred_label"] == df[answer_col].astype(str)
    df["answer_str"] = df[answer_col].astype(str)

    n = len(df)
    accuracy = df["correct"].mean()

    # BCNB has a flat `Task` column instead of TCGA's Broad/Narrow Category +
    # Tumor columns. Detect by filename first, then fall back to column shape.
    is_bcnb = ("_vqa_bcnb" in path.name) or (
        "Task" in df.columns
        and "Broad Category" not in df.columns
        and "Tumor" not in df.columns
    )

    # ── BCNB: per-task accuracy + Macro-F1 ──
    by_task: dict[str, float] = {}
    task_macro: dict[str, dict[str, float]] = {}
    macro_overall: dict[str, float] = {}
    if "Task" in df.columns:
        by_task = df.groupby("Task")["correct"].mean().round(4).to_dict()
        for task, grp in df.groupby("Task"):
            task_macro[task] = _compute_macro_prf(
                grp["answer_str"], grp["pred_label"].fillna("")
            )
        macro_overall = _compute_macro_prf(
            df["answer_str"], df["pred_label"].fillna("")
        )

    # ── All samples metrics ──
    by_broad: dict[str, float] = {}
    if "Broad Category" in df.columns:
        by_broad = df.groupby("Broad Category")["correct"].mean().round(4).to_dict()

    by_tumor: dict[str, float] = {}
    by_tumor_n: dict[str, int] = {}
    if "Tumor" in df.columns:
        by_tumor = df.groupby("Tumor")["correct"].mean().round(4).to_dict()
        by_tumor_n = df.groupby("Tumor")["correct"].count().to_dict()

    # ── 10 TCGA benchmark tumors metrics ──
    by_broad_10: dict[str, float] = {}
    macro_metrics_10: dict[str, dict[str, float]] = {}
    by_tumor_10: dict[str, float] = {}
    accuracy_10_micro: float | None = None
    accuracy_10_macro: float | None = None

    if "Tumor" in df.columns and "Broad Category" in df.columns:
        df_10 = df[df["Tumor"].isin(_TCGA_BENCHMARK_TUMORS)]
        if not df_10.empty:
            by_broad_10 = (
                df_10.groupby("Broad Category")["correct"].mean().round(4).to_dict()
            )

            for cat, grp in df_10.groupby("Broad Category"):
                macro_metrics_10[cat] = _compute_macro_prf(
                    grp["answer_str"], grp["pred_label"].fillna("")
                )

            by_tumor_10 = df_10.groupby("Tumor")["correct"].mean().round(4).to_dict()

            accuracy_10_micro = round(float(df_10["correct"].mean()), 4)

            accuracy_10_macro = round(
                float(df_10.groupby("Tumor")["correct"].mean().mean()), 4
            )

    # ── Narrow-category accuracy within 10 TCGA benchmark tumors ──
    by_narrow_10: dict[str, dict[str, float]] = {}
    if "Tumor" in df.columns and "Broad Category" in df.columns and "Narrow Category" in df.columns:
        df_10 = df[df["Tumor"].isin(_TCGA_BENCHMARK_TUMORS)]
        if not df_10.empty:
            for broad, broad_grp in df_10.groupby("Broad Category"):
                by_narrow_10[str(broad)] = (
                    broad_grp.groupby("Narrow Category")["correct"].mean().round(4).to_dict()
                )

    return {
        "file": path.name,
        "n": n,
        "dataset": "bcnb" if is_bcnb else "tcga",
        "accuracy": round(accuracy, 4),
        "by_task": by_task,
        "task_macro": task_macro,
        "macro_overall": macro_overall,
        "by_broad": by_broad,
        "by_tumor": by_tumor,
        "by_broad_10": by_broad_10,
        "macro_metrics_10": macro_metrics_10,
        "by_tumor_10": by_tumor_10,
        "accuracy_10_micro": accuracy_10_micro,
        "accuracy_10_macro": accuracy_10_macro,
        "by_narrow_10": by_narrow_10,
        "by_tumor_n": by_tumor_n,
    }


# ── Table printing helpers ────────────────────────────────────────────────────


def _print_table(
    title: str, subtitle: str, header_cols: list[str], rows: list[dict[str, str]]
) -> None:
    """Print a formatted ASCII table."""
    col_widths: dict[str, int] = {col: len(col) for col in header_cols}
    for data_row in rows:
        for col in header_cols:
            col_widths[col] = max(col_widths[col], len(data_row.get(col, "")))

    sep = "+-" + "-+-".join("-" * col_widths[c] for c in header_cols) + "-+"
    print()
    print(title)
    if subtitle:
        print(subtitle)
    print(sep)
    print("| " + " | ".join(c.ljust(col_widths[c]) for c in header_cols) + " |")
    print(sep)
    for data_row in rows:
        print(
            "| "
            + " | ".join(data_row.get(c, "").ljust(col_widths[c]) for c in header_cols)
            + " |"
        )
    print(sep)


# ── Stage 2 table output ─────────────────────────────────────────────────────

# Task order for SlideBench-VQA (BCNB), matching the dataset CSV.
_BCNB_TASKS = [
    "Tumor",
    "ER",
    "PR",
    "HER2",
    "HER2 Expression",
    "Molecular subtype",
    "Histological grading",
]


def _print_bcnb_table(rows: list[dict]) -> None:
    """Print BCNB results: overall accuracy + Macro-F1, then per-task accuracy."""
    rows = sorted(rows, key=lambda r: -r["accuracy"])

    method_col = "Method"
    overall_cols = [method_col, "N", "Accuracy", "Macro-F1"]
    overall_rows: list[dict[str, str]] = []
    for row in rows:
        macro_f1 = row.get("macro_overall", {}).get("Macro-F1")
        overall_rows.append(
            {
                method_col: _extract_method_name(row["file"]),
                "N": str(row["n"]),
                "Accuracy": f"{row['accuracy'] * 100:.2f}",
                "Macro-F1": f"{macro_f1 * 100:.2f}" if macro_f1 is not None else "—",
            }
        )
    _print_table(
        "SlideBench-VQA (BCNB). Close-ended VQA accuracy (%) — all tasks.",
        "Accuracy and macro-averaged F1 over the full benchmark.",
        overall_cols,
        overall_rows,
    )

    has_tasks = any(r.get("by_task") for r in rows)
    if not has_tasks:
        return
    task_cols = [method_col] + _BCNB_TASKS + ["AVG"]
    task_rows: list[dict[str, str]] = []
    for row in rows:
        by_task = row.get("by_task", {})
        if not by_task:
            continue
        row_data = {method_col: _extract_method_name(row["file"])}
        for t in _BCNB_TASKS:
            row_data[t] = f"{by_task[t] * 100:.2f}" if t in by_task else "—"
        row_data["AVG"] = f"{row['accuracy'] * 100:.2f}"
        task_rows.append(row_data)
    _print_table(
        "SlideBench-VQA (BCNB). Accuracy (%) per task.",
        "AVG = sample-size-weighted average across all questions.",
        task_cols,
        task_rows,
    )


def _print_all_tumors_table(rows: list[dict]) -> None:
    """Print per-tumor micro accuracy for ALL tumor types present in the data."""
    all_tumors: list[str] = sorted(
        {t for row in rows for t in row.get("by_tumor", {}).keys()}
    )
    if not all_tumors:
        return

    ref_n = next((row["by_tumor_n"] for row in rows if row.get("by_tumor_n")), {})

    method_col = "Method"
    n_row_label = "N"
    cols = [method_col] + all_tumors + ["Micro AVG", "Macro AVG"]

    table_rows: list[dict[str, str]] = []

    n_row: dict[str, str] = {method_col: n_row_label}
    for t in all_tumors:
        n_row[t] = str(ref_n.get(t, "?"))
    n_row["Micro AVG"] = ""
    n_row["Macro AVG"] = ""
    table_rows.append(n_row)

    for row in rows:
        by_tumor = row.get("by_tumor", {})
        if not by_tumor:
            continue
        method = _extract_method_name(row["file"])
        row_data = {method_col: method}
        for t in all_tumors:
            row_data[t] = f"{by_tumor[t] * 100:.2f}" if t in by_tumor else "—"
        row_data["Micro AVG"] = f"{row['accuracy'] * 100:.2f}"
        tumor_vals = [by_tumor[t] for t in all_tumors if t in by_tumor]
        row_data["Macro AVG"] = (
            f"{sum(tumor_vals) / len(tumor_vals) * 100:.2f}" if tumor_vals else "—"
        )
        table_rows.append(row_data)

    benchmark_set = set(_TCGA_BENCHMARK_TUMORS)
    marked_cols = [method_col] + [
        f"{t}*" if t in benchmark_set else t for t in all_tumors
    ] + ["Micro AVG", "Macro AVG"]
    tumor_key_map = {
        t: (f"{t}*" if t in benchmark_set else t) for t in all_tumors
    }
    marked_rows: list[dict[str, str]] = []
    for r in table_rows:
        new_r = {method_col: r[method_col]}
        for t in all_tumors:
            new_r[tumor_key_map[t]] = r.get(t, "")
        new_r["Micro AVG"] = r.get("Micro AVG", "")
        new_r["Macro AVG"] = r.get("Macro AVG", "")
        marked_rows.append(new_r)

    _print_table(
        "All-tumor VQA accuracy (%) — full TCGA test set.",
        f"* = 10 benchmark tumors. Micro AVG = pooled over all questions. "
        f"Macro AVG = equal weight per tumor. Total tumors: {len(all_tumors)}.",
        marked_cols,
        marked_rows,
    )


def _print_detailed_test_performance(rows: list[dict]) -> None:
    """Print DETAILED TEST PERFORMANCE tables (narrow-category breakdown)."""
    _CONFIG = [
        ("Microscopy", _SLIDECHAT_MICROSCOPY_SUBCATS),
        ("Diagnosis", _SLIDECHAT_DIAGNOSIS_SUBCATS),
        ("Clinical", _SLIDECHAT_CLINICAL_SUBCATS),
    ]

    for broad_cat, subcats in _CONFIG:
        method_col = "Method"
        cols = [method_col] + subcats + ["Overall"]

        table_rows: list[dict[str, str]] = []

        for row in rows:
            by_narrow_10 = row.get("by_narrow_10", {})
            if broad_cat not in by_narrow_10:
                continue
            narrow_accs = by_narrow_10[broad_cat]
            by_broad_10 = row.get("by_broad_10", {})
            row_data = {method_col: _extract_method_name(row["file"])}
            for sc in subcats:
                row_data[sc] = f"{narrow_accs[sc] * 100:.2f}" if sc in narrow_accs else "—"
            row_data["Overall"] = (
                f"{by_broad_10[broad_cat] * 100:.2f}" if broad_cat in by_broad_10 else "—"
            )
            table_rows.append(row_data)

        if table_rows:
            _print_table(
                f"DETAILED TEST PERFORMANCE — SlideBench-VQA (TCGA) {broad_cat}.",
                "Accuracy (%) per narrow category.",
                cols,
                table_rows,
            )


def _print_stage2_table(rows: list[dict]) -> None:
    bcnb_rows = [r for r in rows if r.get("dataset") == "bcnb"]
    rows = [r for r in rows if r.get("dataset") != "bcnb"]
    if bcnb_rows:
        _print_bcnb_table(bcnb_rows)
    if not rows:
        return

    rows = sorted(rows, key=lambda r: -(r.get("accuracy_10_micro") or r["accuracy"]))

    _BROAD_CATS = ["Microscopy", "Diagnosis", "Clinical"]

    # ── Broad-category accuracy — 10 tumors ──
    has_broad_10 = any(r.get("by_broad_10") for r in rows)
    if has_broad_10:
        method_col = "Method"
        cols = [
            method_col,
            "Microscopy",
            "Diagnosis",
            "Clinical",
            "Overall (micro)",
            "Overall (macro)",
        ]

        table_rows: list[dict[str, str]] = []

        for row in rows:
            by_broad_10 = row.get("by_broad_10", {})
            m10 = row.get("accuracy_10_micro")
            row_data = {method_col: _extract_method_name(row["file"])}
            for cat in _BROAD_CATS:
                row_data[cat] = (
                    f"{by_broad_10[cat] * 100:.2f}" if cat in by_broad_10 else "—"
                )
            row_data["Overall (micro)"] = f"{m10 * 100:.2f}" if m10 is not None else "—"
            cat_vals = [
                by_broad_10[cat] * 100 for cat in _BROAD_CATS if cat in by_broad_10
            ]
            row_data["Overall (macro)"] = (
                f"{sum(cat_vals) / len(cat_vals):.2f}" if cat_vals else "—"
            )
            table_rows.append(row_data)

        _print_table(
            "VQA accuracy (%) on SlideBench-VQA (TCGA) — 10 benchmark tumors.",
            "Filtered to 10 benchmark tumors (BLCA BRCA COAD GBM HNSC LGG LUAD LUSC READ SKCM).",
            cols,
            table_rows,
        )

    # ── Accuracy + Macro-P/R/F1 by broad category ──
    has_macro_10 = any(r.get("macro_metrics_10") for r in rows)
    if has_macro_10:
        for cat in _BROAD_CATS:
            method_col = "Method"
            cols = [method_col, "Acc.", "Macro-P", "Macro-R", "Macro-F1"]

            table_rows: list[dict[str, str]] = []

            for row in rows:
                by_broad_10 = row.get("by_broad_10", {})
                macro_10 = row.get("macro_metrics_10", {})
                if cat in by_broad_10 or cat in macro_10:
                    acc_val = (
                        f"{by_broad_10[cat] * 100:.2f}" if cat in by_broad_10 else "—"
                    )
                    if cat in macro_10:
                        m = macro_10[cat]
                        p_val = f"{m['Macro-P'] * 100:.2f}"
                        r_val = f"{m['Macro-R'] * 100:.2f}"
                        f1_val = f"{m['Macro-F1'] * 100:.2f}"
                    else:
                        p_val = r_val = f1_val = "—"
                    table_rows.append(
                        {
                            method_col: _extract_method_name(row["file"]),
                            "Acc.": acc_val,
                            "Macro-P": p_val,
                            "Macro-R": r_val,
                            "Macro-F1": f1_val,
                        }
                    )

            if table_rows:
                _print_table(
                    f"{cat} — SlideBench-VQA (TCGA), 10 benchmark tumors.",
                    "Accuracy and macro-averaged metrics.",
                    cols,
                    table_rows,
                )

    # ── Per-cancer-type accuracy — 10 tumors ──
    has_tumor_10 = any(r.get("by_tumor_10") for r in rows)
    if has_tumor_10:
        method_col = "Method"
        tumor_cols = _TCGA_BENCHMARK_TUMORS
        cols = [method_col] + tumor_cols + ["AVG"]

        table_rows: list[dict[str, str]] = []

        for row in rows:
            by_tumor_10 = row.get("by_tumor_10", {})
            if not by_tumor_10:
                continue
            row_data = {method_col: _extract_method_name(row["file"])}
            for t in tumor_cols:
                row_data[t] = f"{by_tumor_10[t] * 100:.2f}" if t in by_tumor_10 else "—"
            m10 = row.get("accuracy_10_micro")
            row_data["AVG"] = f"{m10 * 100:.2f}" if m10 is not None else "—"
            table_rows.append(row_data)

        _print_table(
            "VQA accuracy (%) per cancer type — 10 TCGA benchmark tumors.",
            "AVG = sample-size-weighted average (micro accuracy over 10 tumors).",
            cols,
            table_rows,
        )

    # ── All-tumor per-cancer accuracy ──
    has_by_tumor = any(r.get("by_tumor") for r in rows)
    if has_by_tumor:
        _print_all_tumors_table(rows)

    # ── Detailed narrow-category breakdown ──
    has_narrow_10 = any(r.get("by_narrow_10") for r in rows)
    if has_narrow_10:
        _print_detailed_test_performance(rows)


# ── entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "files", nargs="*", help="CSV files to score (default: all in results/)"
    )
    ap.add_argument(
        "--stage1", action="store_true", help="Score stage 1 (caption) files only"
    )
    ap.add_argument(
        "--stage2", action="store_true", help="Score stage 2 (VQA) files only"
    )
    ap.add_argument(
        "--bcnb", action="store_true", help="Score BCNB VQA results (default: TCGA)"
    )
    ap.add_argument(
        "--wsibench", action="store_true", help="Score WSI-Bench full test set results"
    )
    ap.add_argument(
        "--wsibench-report",
        dest="wsibench_report",
        action="store_true",
        help="Score WSI-Bench Report-only subset results",
    )
    args = ap.parse_args()

    if args.files:
        all_paths = [Path(p) for p in args.files]
    else:
        results_dir = Path(__file__).parent / "results"
        all_paths = sorted(results_dir.glob("*.csv"))
        if not all_paths:
            print(f"No CSVs found in {results_dir}")
            return

    valid_paths: list[Path] = []
    for path in all_paths:
        if not path.exists():
            print(f"[ERROR] File not found: {path}")
        else:
            valid_paths.append(path)

    stage1_paths = [p for p in valid_paths if _is_stage1(p)]
    stage2_paths = [p for p in valid_paths if _is_stage2(p)]
    wsibench_paths = [p for p in valid_paths if _is_wsibench(p)]
    other_paths = [
        p
        for p in valid_paths
        if not _is_stage1(p) and not _is_stage2(p) and not _is_wsibench(p)
    ]

    for p in other_paths:
        print(
            f"[SKIP] {p.name} — filename has neither '_caption_', '_vqa_', nor '_wsibench'; skipping"
        )

    any_filter = args.stage1 or args.stage2 or args.wsibench or args.wsibench_report

    show1 = args.stage1 or not any_filter
    show2 = args.stage2 or not any_filter
    show_wb = args.wsibench or args.wsibench_report or not any_filter

    # ── Stage 1 ──
    if show1 and stage1_paths:
        print(f"\n{'─'*20} Stage 1 — Caption (BLEU / ROUGE) {'─'*20}")
        s1_rows: list[dict] = []
        with ProcessPoolExecutor() as ex:
            futures = {ex.submit(score_stage1_csv, p): p for p in stage1_paths}
            for future in as_completed(futures):
                result = future.result()
                if result:
                    s1_rows.append(result)
        if s1_rows:
            _print_stage1_table(s1_rows)

    # ── Stage 2 ──
    if show2 and stage2_paths:
        if args.bcnb:
            stage2_paths = [p for p in stage2_paths if "_vqa_bcnb" in p.name]
        else:
            stage2_paths = [p for p in stage2_paths if "_vqa_bcnb" not in p.name]
    if show2 and stage2_paths:
        print(f"\n{'─'*20} Stage 2 — VQA (Accuracy) {'─'*20}")
        s2_rows: list[dict] = []
        with ProcessPoolExecutor() as ex:
            futures = {ex.submit(score_stage2_csv, p): p for p in stage2_paths}
            for future in as_completed(futures):
                result = future.result()
                if result:
                    s2_rows.append(result)
        if s2_rows:
            _print_stage2_table(s2_rows)

    # ── WSI-Bench ──
    if show_wb and wsibench_paths:
        if args.wsibench_report and not args.wsibench:
            wsibench_paths = [p for p in wsibench_paths if "_wsibench_report" in p.name]
        elif args.wsibench and not args.wsibench_report:
            wsibench_paths = [
                p for p in wsibench_paths if "_wsibench_report" not in p.name
            ]
    if show_wb and wsibench_paths:
        print(f"\n{'─'*20} WSI-Bench — Open-ended (BLEU / ROUGE) {'─'*20}")
        wb_rows: list[dict] = []
        with ProcessPoolExecutor() as ex:
            futures = {ex.submit(score_wsibench_csv, p): p for p in wsibench_paths}
            for future in as_completed(futures):
                result = future.result()
                if result:
                    wb_rows.append(result)
        if wb_rows:
            _print_wsibench_table(wb_rows)


if __name__ == "__main__":
    main()
