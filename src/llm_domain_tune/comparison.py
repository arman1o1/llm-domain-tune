"""Baseline vs. fine-tuned evaluation comparison and summary export."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from llm_domain_tune.metrics import compute_classification_metrics


def _finite_float(value: Any, default: float = 0.0) -> float:
    """Convert value to a finite Python float, falling back to default on NaN/Inf/errors."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def summarize_eval_df(df: pd.DataFrame) -> dict[str, float]:
    """Compute aggregate accuracy, macro-F1, ROUGE-1, ROUGE-L, and unknown rate from a DataFrame."""
    total = len(df)
    if total == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "rouge1": 0.0,
            "rougeL": 0.0,
            "unknown_rate": 0.0,
            "num_samples": 0.0,
        }

    if "gold_decision" in df.columns and "pred_decision" in df.columns:
        cls_metrics = compute_classification_metrics(
            df["gold_decision"].fillna("").astype(str).tolist(),
            df["pred_decision"].fillna("").astype(str).tolist(),
        )
        accuracy = cls_metrics["accuracy"]
        macro_f1 = cls_metrics["macro_f1"]
        unknown_rate = cls_metrics["unknown_rate"]
    else:
        if "is_correct" in df.columns:
            correct_series = pd.to_numeric(df["is_correct"], errors="coerce").fillna(0.0)
            correct = _finite_float(correct_series.sum())
        else:
            correct = 0.0
        accuracy = _finite_float(correct / total)
        macro_f1 = 0.0
        unknown_rate = 0.0

    rouge1 = (
        _finite_float(pd.to_numeric(df["rouge1"], errors="coerce").mean())
        if "rouge1" in df.columns
        else 0.0
    )
    rouge_l = (
        _finite_float(pd.to_numeric(df["rougeL"], errors="coerce").mean())
        if "rougeL" in df.columns
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "rouge1": rouge1,
        "rougeL": rouge_l,
        "unknown_rate": unknown_rate,
        "num_samples": float(total),
    }


def build_comparison_summary(
    base_df: pd.DataFrame,
    ft_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a formatted comparison DataFrame and structured JSON summary."""
    base_stats = summarize_eval_df(base_df)
    ft_stats = summarize_eval_df(ft_df)

    rows = [
        ("Decision Accuracy", "accuracy"),
        ("Decision Macro-F1", "macro_f1"),
        ("Explanation ROUGE-1", "rouge1"),
        ("Explanation ROUGE-L", "rougeL"),
        ("Unknown Decision Rate", "unknown_rate"),
    ]

    comparison_records: list[dict[str, str]] = []
    deltas: dict[str, float] = {}
    for label, key in rows:
        b_val = base_stats[key]
        f_val = ft_stats[key]
        diff = f_val - b_val
        deltas[key] = round(diff, 6)
        comparison_records.append(
            {
                "Metric": label,
                "Base Model": f"{b_val:.4f}",
                "Fine-Tuned Model": f"{f_val:.4f}",
                "Improvement": f"{diff:+.4f}",
            }
        )

    df_comparison = pd.DataFrame(comparison_records)
    summary_payload: dict[str, Any] = {
        "base": {k: round(v, 6) for k, v in base_stats.items()},
        "fine_tuned": {k: round(v, 6) for k, v in ft_stats.items()},
        "delta": deltas,
    }
    return df_comparison, summary_payload


def save_comparison_outputs(
    base_csv: Path,
    ft_csv: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, Path, Path]:
    """Read baseline and fine-tuned eval CSVs and save CSV + JSON comparison summaries."""
    df_base = pd.read_csv(base_csv, encoding="utf-8")
    df_ft = pd.read_csv(ft_csv, encoding="utf-8")
    df_comparison, payload = build_comparison_summary(df_base, df_ft)

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_csv = output_dir / "comparison_summary.csv"
    comparison_json = output_dir / "comparison_summary.json"

    df_comparison.to_csv(comparison_csv, index=False, encoding="utf-8", lineterminator="\n")
    comparison_json.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return df_comparison, comparison_csv, comparison_json
