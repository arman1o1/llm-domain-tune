"""Classification and explanation ROUGE metrics with pure-Python fallback."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from llm_domain_tune.config import VALID_DECISIONS

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class EvalMetrics:
    """Aggregated evaluation metrics across a dataset."""

    accuracy: float
    macro_f1: float
    rouge1: float
    rougeL: float
    unknown_rate: float
    num_samples: int

    def to_dict(self) -> dict[str, float | int]:
        """Return metrics as a JSON-serializable dictionary."""
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "rouge1": self.rouge1,
            "rougeL": self.rougeL,
            "unknown_rate": self.unknown_rate,
            "num_samples": self.num_samples,
        }


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _f1_from_counts(overlap: int, ref_len: int, pred_len: int) -> float:
    if overlap <= 0 or ref_len <= 0 or pred_len <= 0:
        return 0.0
    precision = overlap / pred_len
    recall = overlap / ref_len
    return (2.0 * precision * recall) / (precision + recall)


def _lcs_length(ref_tokens: Sequence[str], pred_tokens: Sequence[str]) -> int:
    if not ref_tokens or not pred_tokens:
        return 0
    prev = [0] * (len(pred_tokens) + 1)
    for r_tok in ref_tokens:
        curr = [0] * (len(pred_tokens) + 1)
        for j, p_tok in enumerate(pred_tokens, start=1):
            if r_tok == p_tok:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def compute_rouge_fallback(reference: str, prediction: str) -> dict[str, float]:
    """Pure-Python ROUGE-1 and ROUGE-L F1 scorer when rouge-score is unavailable."""
    ref_tokens = _tokenize(reference)
    pred_tokens = _tokenize(prediction)
    if not ref_tokens or not pred_tokens:
        return {"rouge1": 0.0, "rougeL": 0.0}

    ref_counts = Counter(ref_tokens)
    pred_counts = Counter(pred_tokens)
    overlap = sum((ref_counts & pred_counts).values())
    rouge1 = _f1_from_counts(overlap, len(ref_tokens), len(pred_tokens))

    lcs = _lcs_length(ref_tokens, pred_tokens)
    rouge_l = _f1_from_counts(lcs, len(ref_tokens), len(pred_tokens))
    return {"rouge1": rouge1, "rougeL": rouge_l}


class RougeEvaluator:
    """Reusable ROUGE-1 / ROUGE-L evaluator using rouge-score if installed."""

    def __init__(self, use_stemmer: bool = True) -> None:
        self._scorer = None
        try:
            from rouge_score import rouge_scorer

            self._scorer = rouge_scorer.RougeScorer(
                ["rouge1", "rougeL"],
                use_stemmer=use_stemmer,
            )
        except ImportError:
            self._scorer = None

    @property
    def backend(self) -> str:
        """Return active ROUGE backend name ('rouge-score' or 'fallback')."""
        return "rouge-score" if self._scorer is not None else "fallback"

    def score(self, reference: str, prediction: str) -> dict[str, float]:
        """Compute ROUGE-1 and ROUGE-L F1 scores for a single reference/prediction pair."""
        if self._scorer is not None:
            raw = self._scorer.score(reference, prediction)
            return {
                "rouge1": float(raw["rouge1"].fmeasure),
                "rougeL": float(raw["rougeL"].fmeasure),
            }
        return compute_rouge_fallback(reference, prediction)


def compute_rouge_pair(reference: str, prediction: str) -> dict[str, float]:
    """Convenience function to score a single reference/prediction explanation pair."""
    return RougeEvaluator().score(reference, prediction)


def compute_classification_metrics(
    gold_decisions: Sequence[str],
    pred_decisions: Sequence[str],
) -> dict[str, float]:
    """Compute decision accuracy, macro-F1, and unknown-prediction rate."""
    if len(gold_decisions) != len(pred_decisions):
        raise ValueError("gold_decisions and pred_decisions must have the same length.")

    total = len(gold_decisions)
    if total == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "unknown_rate": 0.0,
            "valid_count": 0.0,
            "correct_count": 0.0,
        }

    norm_gold = [str(g).strip().lower() for g in gold_decisions]
    norm_pred = [str(p).strip().lower() for p in pred_decisions]

    valid_pairs = [
        (g, p) for g, p in zip(norm_gold, norm_pred, strict=True) if g in VALID_DECISIONS
    ]
    valid_count = len(valid_pairs)
    correct_count = sum(1 for g, p in valid_pairs if g == p)
    accuracy = correct_count / valid_count if valid_count > 0 else 0.0

    present_classes = [
        label for label in VALID_DECISIONS if any(g == label for g, _ in valid_pairs)
    ]
    f1_scores: list[float] = []
    for label in present_classes:
        tp = sum(1 for g, p in valid_pairs if g == label and p == label)
        fp = sum(1 for g, p in valid_pairs if g != label and p == label)
        fn = sum(1 for g, p in valid_pairs if g == label and p != label)
        denom = (2 * tp) + fp + fn
        f1_scores.append((2.0 * tp) / denom if denom > 0 else 0.0)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    unknown_rate = sum(1 for p in norm_pred if p not in VALID_DECISIONS) / total

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "unknown_rate": unknown_rate,
        "valid_count": float(valid_count),
        "correct_count": float(correct_count),
    }
