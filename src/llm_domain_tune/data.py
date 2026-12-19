"""PubMedQA sample formatting, deterministic splitting, and lazy HF dataset loading."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from llm_domain_tune.config import DatasetConfig

SYSTEM_PROMPT = (
    "You are an expert biomedical research assistant. Analyze the provided abstract context "
    "and answer the user's question with either 'yes', 'no', or 'maybe', and then provide a "
    "detailed explanation."
)


def extract_context_text(raw_context: Any) -> str:
    """Safely extract plain abstract text from PubMedQA context structures."""
    if raw_context is None:
        return ""
    if isinstance(raw_context, str):
        return raw_context.strip()
    if isinstance(raw_context, (bytes, bytearray)):
        return raw_context.decode("utf-8", errors="replace").strip()
    if isinstance(raw_context, Mapping):
        contexts = raw_context.get("contexts", [])
        if isinstance(contexts, str):
            return contexts.strip()
        if isinstance(contexts, (bytes, bytearray)):
            return contexts.decode("utf-8", errors="replace").strip()
        if isinstance(contexts, Sequence):
            return "\n".join(
                str(line).strip() for line in contexts if line is not None and str(line).strip()
            )
        return ""
    if isinstance(raw_context, Sequence):
        return "\n".join(
            str(line).strip() for line in raw_context if line is not None and str(line).strip()
        )
    return str(raw_context).strip()


def format_sample(item: Mapping[str, Any]) -> dict[str, Any]:
    """Format a single PubMedQA record into chat-template messages and metadata."""
    context_text = extract_context_text(item.get("context"))
    question = str(item.get("question") or "").strip()
    final_decision = str(item.get("final_decision") or "").strip().lower()
    long_answer = str(item.get("long_answer") or "").strip()

    user_content = f"Context:\n{context_text}\n\nQuestion:\n{question}"
    assistant_content = f"Answer: {final_decision}\n\nExplanation:\n{long_answer}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]

    return {
        "messages": messages,
        "final_decision": final_decision,
        "long_answer": long_answer,
        "question": question,
        "context_text": context_text,
    }


def split_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    test_size: float = 0.1,
    val_size: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically shuffle and split formatted samples into train/validation/test."""
    if len(samples) < 3:
        raise ValueError("At least 3 samples are required to create train/validation/test splits.")
    if not (0.0 < test_size < 1.0) or not (0.0 < val_size < 1.0) or (test_size + val_size >= 1.0):
        raise ValueError("test_size and val_size must be in (0, 1) and sum to < 1.0.")

    formatted = [format_sample(item) for item in samples]
    rng = random.Random(seed)
    rng.shuffle(formatted)

    n = len(formatted)
    n_test = max(1, round(n * test_size))
    n_val = max(1, round(n * val_size))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1

    test_split = formatted[:n_test]
    val_split = formatted[n_test : n_test + n_val]
    train_split = formatted[n_test + n_val :]

    return {
        "train": train_split,
        "validation": val_split,
        "test": test_split,
    }


def get_builtin_mock_samples() -> list[dict[str, Any]]:
    """Return compact offline PubMedQA-style records for dry-run smoke tests."""
    return [
        {
            "context": {
                "contexts": [
                    "A randomized trial enrolled 240 patients with hypertension.",
                    "Daily low-dose therapy reduced systolic blood pressure by 11 mmHg (p < 0.01).",
                ]
            },
            "question": "Does daily low-dose therapy significantly reduce systolic blood pressure?",
            "final_decision": "yes",
            "long_answer": (
                "Yes, the randomized trial demonstrated a statistically significant 11 mmHg "
                "reduction in systolic blood pressure."
            ),
        },
        {
            "context": {
                "contexts": [
                    "We evaluated rapid biomarker screening in 180 emergency admissions.",
                    "No significant difference in 30-day mortality was observed (p = 0.64).",
                ]
            },
            "question": "Does rapid biomarker screening lower 30-day mortality?",
            "final_decision": "no",
            "long_answer": (
                "No, rapid biomarker screening showed no statistically significant effect on "
                "30-day mortality compared with standard care."
            ),
        },
        {
            "context": {
                "contexts": [
                    "A small pilot cohort of 28 patients showed improved sleep scores.",
                    "Larger multi-center trials are needed to confirm long-term efficacy.",
                ]
            },
            "question": "Is the sleep intervention proven effective for long-term use?",
            "final_decision": "maybe",
            "long_answer": (
                "The small pilot study suggests short-term benefit, but larger multi-center "
                "trials are required to establish long-term efficacy."
            ),
        },
        {
            "context": {
                "contexts": [
                    "Meta-analysis of 14 studies assessed preoperative physiotherapy.",
                    "Postoperative pulmonary complications fell by 32% in the intervention arm.",
                ]
            },
            "question": "Does preoperative physiotherapy reduce postoperative pulmonary risk?",
            "final_decision": "yes",
            "long_answer": (
                "Yes, pooled results across 14 studies indicate a 32% reduction in postoperative "
                "pulmonary complications."
            ),
        },
        {
            "context": {
                "contexts": [
                    "Retrospective review of 510 appendectomy cases compared two suture materials.",
                    "Wound infection rates were identical between groups (4.1% vs 4.2%).",
                ]
            },
            "question": "Does suture material change wound infection rates after appendectomy?",
            "final_decision": "no",
            "long_answer": (
                "No, wound infection rates were virtually identical between the two suture groups."
            ),
        },
        {
            "context": {
                "contexts": [
                    "Observational data suggested modest glycemic improvement with evening walks.",
                    "Confounding dietary factors could not be ruled out.",
                ]
            },
            "question": "Do evening walks independently improve glycemic control?",
            "final_decision": "maybe",
            "long_answer": (
                "Evening walks were associated with modest improvement, but observational "
                "confounding prevents definitive causal conclusions."
            ),
        },
    ]


def get_pubmed_qa_dataset(
    mock: bool = False,
    test_size: float = 0.1,
    val_size: float = 0.1,
    seed: int = 42,
    config: DatasetConfig | None = None,
) -> Any:
    """Load qiaojin/PubMedQA from Hugging Face and return formatted DatasetDict splits."""
    try:
        from datasets import Dataset, DatasetDict, load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading PubMedQA requires the 'datasets' package. "
            'Install ML extras with: pip install -e ".[ml]"'
        ) from exc

    cfg = config or DatasetConfig(
        mock=mock,
        test_size=test_size,
        val_size=val_size,
        seed=seed,
    )

    raw_dataset = load_dataset(cfg.dataset_name, cfg.subset)["train"]

    if cfg.mock:
        raw_dataset = raw_dataset.select(range(min(cfg.mock_size, len(raw_dataset))))

    holdout = cfg.test_size + cfg.val_size
    train_test = raw_dataset.train_test_split(test_size=holdout, seed=cfg.seed)
    val_ratio = cfg.val_size / holdout
    val_test = train_test["test"].train_test_split(test_size=1.0 - val_ratio, seed=cfg.seed)
    split_dict = DatasetDict(
        {
            "train": train_test["train"],
            "validation": val_test["train"],
            "test": val_test["test"],
        }
    )

    formatted_splits = {
        name: Dataset.from_list([format_sample(row) for row in split])
        for name, split in split_dict.items()
    }
    return DatasetDict(formatted_splits)
