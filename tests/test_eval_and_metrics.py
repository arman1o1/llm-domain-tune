"""CPU-runnable tests for metrics, mocked model evaluation, comparison, and training helpers."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from llm_domain_tune.comparison import (
    build_comparison_summary,
    save_comparison_outputs,
    summarize_eval_df,
)
from llm_domain_tune.data import format_sample, get_builtin_mock_samples
from llm_domain_tune.evaluate import (
    _from_pretrained_with_dtype,
    _resolve_model_device,
    evaluate_model,
)
from llm_domain_tune.metrics import (
    RougeEvaluator,
    compute_classification_metrics,
    compute_rouge_fallback,
)
from llm_domain_tune.train import resolve_num_proc


class _DummyBatch(dict[str, Any]):
    def to(self, _device: Any) -> _DummyBatch:
        return self


class _MockTokenizer:
    pad_token_id = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert not tokenize
        assert add_generation_prompt
        return messages[-1]["content"]

    def __call__(self, prompt: str, return_tensors: str = "pt") -> _DummyBatch:
        assert return_tensors == "pt"
        # Encode prompt as 3 dummy token IDs
        return _DummyBatch(input_ids=[[1, 2, 3]])

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens
        mapping = {
            101: "Answer: yes\n\nExplanation:\nThe randomized trial reduced blood pressure.",
            102: "Answer: no\n\nExplanation:\nNo difference in 30-day mortality was found.",
        }
        return mapping[token_ids[0]]


class _MockModel:
    device = "cpu"

    def __init__(self, responses: list[int]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def generate(self, **kwargs: Any) -> list[list[int]]:
        prompt_ids = kwargs["input_ids"][0]
        token = self._responses[self._idx]
        self._idx += 1
        return [[*prompt_ids, token]]


class TestMetrics:
    def test_rouge_fallback_identical_and_disjoint(self) -> None:
        same = compute_rouge_fallback("Blood pressure decreased.", "Blood pressure decreased.")
        assert same["rouge1"] == pytest.approx(1.0)
        assert same["rougeL"] == pytest.approx(1.0)

        disjoint = compute_rouge_fallback("alpha beta", "gamma delta")
        assert disjoint["rouge1"] == 0.0
        assert disjoint["rougeL"] == 0.0

        empty = compute_rouge_fallback("", "something")
        assert empty["rouge1"] == 0.0

    def test_rouge_evaluator_scores_overlap(self) -> None:
        evaluator = RougeEvaluator()
        scores = evaluator.score(
            "Daily low-dose therapy reduced systolic blood pressure.",
            "Low-dose therapy reduced blood pressure.",
        )
        assert 0.5 < scores["rouge1"] <= 1.0
        assert 0.5 < scores["rougeL"] <= 1.0

    def test_classification_metrics_accuracy_macro_f1_and_unknown(self) -> None:
        gold = ["yes", "no", "maybe", "yes"]
        pred = ["yes", "no", "unknown", "no"]
        metrics = compute_classification_metrics(gold, pred)

        assert metrics["accuracy"] == pytest.approx(0.5)
        assert metrics["unknown_rate"] == pytest.approx(0.25)
        assert 0.0 < metrics["macro_f1"] < 1.0

    def test_classification_metrics_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            compute_classification_metrics(["yes"], ["yes", "no"])


class TestEvaluateModel:
    def test_evaluate_model_with_mock_model_and_tokenizer(self) -> None:
        dataset = [format_sample(item) for item in get_builtin_mock_samples()[:2]]
        model = _MockModel(responses=[101, 102])
        tokenizer = _MockTokenizer()

        metrics, df = evaluate_model(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            device="cpu",
            show_progress=False,
        )

        assert len(df) == 2
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["macro_f1"] == pytest.approx(1.0)
        assert metrics["unknown_rate"] == 0.0
        assert metrics["rouge1"] > 0.3
        assert metrics["rougeL"] > 0.3


class TestComparisonAndTrainHelpers:
    def test_comparison_summary_and_file_export(self, tmp_path: Path) -> None:
        base_df = pd.DataFrame(
            [
                {
                    "gold_decision": "yes",
                    "pred_decision": "no",
                    "is_correct": False,
                    "rouge1": 0.25,
                    "rougeL": 0.20,
                },
                {
                    "gold_decision": "no",
                    "pred_decision": "no",
                    "is_correct": True,
                    "rouge1": 0.55,
                    "rougeL": 0.50,
                },
            ]
        )
        ft_df = pd.DataFrame(
            [
                {
                    "gold_decision": "yes",
                    "pred_decision": "yes",
                    "is_correct": True,
                    "rouge1": 0.75,
                    "rougeL": 0.70,
                },
                {
                    "gold_decision": "no",
                    "pred_decision": "no",
                    "is_correct": True,
                    "rouge1": 0.85,
                    "rougeL": 0.80,
                },
            ]
        )

        df_comp, payload = build_comparison_summary(base_df, ft_df)
        assert len(df_comp) == 5
        assert payload["delta"]["accuracy"] == pytest.approx(0.5)
        assert payload["delta"]["rouge1"] == pytest.approx(0.4)

        base_csv = tmp_path / "base.csv"
        ft_csv = tmp_path / "ft.csv"
        base_df.to_csv(base_csv, index=False)
        ft_df.to_csv(ft_csv, index=False)

        _, comp_csv, comp_json = save_comparison_outputs(base_csv, ft_csv, tmp_path / "out")
        assert comp_csv.exists()
        assert comp_json.exists()

    def test_summarize_empty_df(self) -> None:
        stats = summarize_eval_df(pd.DataFrame())
        assert stats["accuracy"] == 0.0
        assert stats["num_samples"] == 0.0

    def test_resolve_num_proc(self) -> None:
        assert resolve_num_proc(16) is None
        assert resolve_num_proc(16, requested=2) == 2
        proc_large = resolve_num_proc(500)
        assert proc_large is not None and 1 <= proc_large <= 4

    def test_comparison_sanitizes_non_finite_and_invalid_values(self, tmp_path: Path) -> None:
        base_df = pd.DataFrame(
            [
                {"is_correct": "bad", "rouge1": "bad", "rougeL": float("inf")},
                {"is_correct": 1, "rouge1": float("nan"), "rougeL": float("nan")},
            ]
        )
        ft_df = pd.DataFrame(
            [
                {"is_correct": 1, "rouge1": float("nan"), "rougeL": 0.5},
            ]
        )
        base_csv = tmp_path / "base.csv"
        ft_csv = tmp_path / "ft.csv"
        base_df.to_csv(base_csv, index=False)
        ft_df.to_csv(ft_csv, index=False)

        _, _, comp_json = save_comparison_outputs(base_csv, ft_csv, tmp_path / "out")

        def _reject_constant(value: str) -> Any:
            raise AssertionError(f"Non-standard JSON constant emitted: {value}")

        payload = json.loads(
            comp_json.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
        )
        assert payload["base"]["rouge1"] == 0.0
        assert payload["base"]["rougeL"] == 0.0
        assert payload["base"]["accuracy"] == pytest.approx(0.5)
        assert payload["fine_tuned"]["rouge1"] == 0.0
        assert payload["fine_tuned"]["rougeL"] == pytest.approx(0.5)

    def test_from_pretrained_with_dtype_respects_transformers_version(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: list[dict[str, Any]] = []

        class _WrapperAutoModel:
            @classmethod
            def from_pretrained(cls, model_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
                record = {"model_id": model_id, **kwargs}
                captured.append(record)
                return record

        fake_tf = types.ModuleType("transformers")
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)

        fake_tf.__version__ = "4.55.2"  # type: ignore[attr-defined]
        _from_pretrained_with_dtype(_WrapperAutoModel, "m", dtype="fp16")
        assert captured[-1] == {"model_id": "m", "torch_dtype": "fp16"}

        fake_tf.__version__ = "4.56.0"  # type: ignore[attr-defined]
        _from_pretrained_with_dtype(_WrapperAutoModel, "m", dtype="bf16")
        assert captured[-1] == {"model_id": "m", "dtype": "bf16"}

        fake_tf.__version__ = "5.1.0rc1"  # type: ignore[attr-defined]
        _from_pretrained_with_dtype(_WrapperAutoModel, "m", dtype="bf16")
        assert captured[-1] == {"model_id": "m", "dtype": "bf16"}

    def test_resolve_model_device_skips_meta(self) -> None:
        class _EmbWeight:
            device = "cuda:0"

        class _Emb:
            weight = _EmbWeight()

        class _ShardedModel:
            device = "meta"

            def get_input_embeddings(self) -> _Emb:
                return _Emb()

        class _MetaOnlyModel:
            device = "meta"

        assert _resolve_model_device(_ShardedModel(), "cpu") == "cuda:0"
        assert _resolve_model_device(_MetaOnlyModel(), "cpu") == "cpu"
