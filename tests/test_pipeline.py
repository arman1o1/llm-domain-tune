"""Unit and integration tests for data formatting, response parsing, config, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from llm_domain_tune.cli import main as cli_main
from llm_domain_tune.config import (
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_MOCK_MODEL_ID,
    DatasetConfig,
    EvalConfig,
    PipelineConfig,
    TrainConfig,
    slugify_model_id,
)
from llm_domain_tune.data import (
    extract_context_text,
    format_sample,
    get_builtin_mock_samples,
    split_samples,
)
from llm_domain_tune.parsing import parse_response, parse_response_structured


class TestDataFormatting:
    def test_format_sample_standard(self) -> None:
        sample = {
            "context": {"contexts": ["Context line 1", "Context line 2"]},
            "question": "Does fine-tuning work?",
            "final_decision": "Yes ",
            "long_answer": "Yes, it adapts the model to domain-specific datasets.",
        }
        formatted = format_sample(sample)

        assert len(formatted["messages"]) == 3
        assert [m["role"] for m in formatted["messages"]] == ["system", "user", "assistant"]
        assert formatted["final_decision"] == "yes"
        assert formatted["long_answer"] == "Yes, it adapts the model to domain-specific datasets."
        assert formatted["question"] == "Does fine-tuning work?"
        assert formatted["context_text"] == "Context line 1\nContext line 2"

    @pytest.mark.parametrize(
        ("raw_context", "expected"),
        [
            (None, ""),
            ("Single abstract string.", "Single abstract string."),
            (["Line A", " ", "Line B"], "Line A\nLine B"),
            ({"contexts": "Inline string"}, "Inline string"),
            ({"contexts": []}, ""),
            (b"abc", "abc"),
            ({"contexts": b"xy"}, "xy"),
            ([None, "Line A", " "], "Line A"),
            ({"contexts": [None, "Line B"]}, "Line B"),
        ],
    )
    def test_extract_context_text_edge_cases(self, raw_context: object, expected: str) -> None:
        assert extract_context_text(raw_context) == expected

    def test_split_samples_is_deterministic(self) -> None:
        raw = get_builtin_mock_samples()
        split_a = split_samples(raw, test_size=0.2, val_size=0.2, seed=7)
        split_b = split_samples(raw, test_size=0.2, val_size=0.2, seed=7)

        assert split_a == split_b
        total = len(split_a["train"]) + len(split_a["validation"]) + len(split_a["test"])
        assert total == len(raw)
        assert len(split_a["train"]) >= 1
        assert len(split_a["validation"]) >= 1
        assert len(split_a["test"]) >= 1

    def test_split_samples_rejects_too_few(self) -> None:
        with pytest.raises(ValueError, match="At least 3"):
            split_samples(get_builtin_mock_samples()[:2])


class TestResponseParsing:
    def test_standard_structured_response(self) -> None:
        text = "Answer: yes\n\nExplanation:\nThe data shows a clear correlation."
        decision, explanation = parse_response(text)
        assert decision == "yes"
        assert explanation == "The data shows a clear correlation."

    def test_markdown_bold_answer_and_explanation(self) -> None:
        text = "**Answer:** **No**.\n\n**Explanation:** No significant difference was found."
        decision, explanation = parse_response(text)
        assert decision == "no"
        assert explanation == "No significant difference was found."

    def test_final_decision_label_overrides_earlier_incidental_word(self) -> None:
        text = (
            "There is no doubt in the abstract.\n"
            "Final decision: yes\n"
            "Reasoning: The primary endpoint reached statistical significance."
        )
        parsed = parse_response_structured(text)
        assert parsed.decision == "yes"
        assert parsed.explanation == "The primary endpoint reached statistical significance."

    def test_leading_decision_fallback(self) -> None:
        text = "Yes, because the study is conclusive."
        decision, explanation = parse_response(text)
        assert decision == "yes"
        assert explanation == "Yes, because the study is conclusive."

    def test_maybe_answer(self) -> None:
        text = "Answer: maybe\nExplanation: Additional research is needed."
        decision, explanation = parse_response(text)
        assert decision == "maybe"
        assert explanation == "Additional research is needed."

    def test_empty_and_unknown_responses(self) -> None:
        assert parse_response("") == ("unknown", "")
        assert parse_response(None) == ("unknown", "")
        decision, explanation = parse_response("Insufficient evidence reported.")
        assert decision == "unknown"
        assert explanation == "Insufficient evidence reported."

    @pytest.mark.parametrize(
        ("text", "expected_decision", "expected_expl"),
        [
            ("Answer: **Yes.**\nBecause X.", "yes", "Because X."),
            ("**Answer: yes.**\nBecause X.", "yes", "Because X."),
            (
                "There is no doubt. (Answer: yes)",
                "yes",
                "There is no doubt. (Answer: yes)",
            ),
            (
                "Question asked for yes/no answer: no clear benefit.\nFinal decision: maybe",
                "maybe",
                "Question asked for yes/no answer: no clear benefit.",
            ),
            (
                "The authors rationale: improve care.\nAnswer: yes\nExplanation: Real explanation.",
                "yes",
                "Real explanation.",
            ),
            (
                "Explanation: The trial succeeded.\n\nFinal decision: yes",
                "yes",
                "The trial succeeded.",
            ),
            ("Answer: yes/no", "unknown", "Answer: yes/no"),
        ],
    )
    def test_parsing_edge_cases(
        self, text: str, expected_decision: str, expected_expl: str
    ) -> None:
        decision, explanation = parse_response(text)
        assert decision == expected_decision
        assert explanation == expected_expl


class TestConfigValidation:
    def test_slugify_model_id(self) -> None:
        assert slugify_model_id("Qwen/Qwen2.5-0.5B-Instruct") == "Qwen_Qwen2.5-0.5B-Instruct"
        assert slugify_model_id("  org\\model:v1  ") == "org_model_v1"

    def test_pipeline_model_resolution(self) -> None:
        assert PipelineConfig().resolved_model_id == DEFAULT_BASE_MODEL_ID
        assert PipelineConfig(mock=True).resolved_model_id == DEFAULT_MOCK_MODEL_ID
        assert PipelineConfig(dry_run=True).resolved_model_id == DEFAULT_MOCK_MODEL_ID
        assert PipelineConfig(model_id="custom/model").resolved_model_id == "custom/model"

    def test_invalid_configs_raise(self) -> None:
        with pytest.raises(ValueError):
            DatasetConfig(test_size=0.6, val_size=0.5)
        with pytest.raises(ValueError):
            TrainConfig(epochs=0)
        with pytest.raises(ValueError):
            TrainConfig(learning_rate=-1e-4)
        with pytest.raises(ValueError):
            TrainConfig(learning_rate=float("nan"))
        with pytest.raises(ValueError):
            TrainConfig(learning_rate=float("inf"))
        with pytest.raises(ValueError):
            PipelineConfig(lora_r=0)
        with pytest.raises(ValueError):
            PipelineConfig(learning_rate=float("nan"))
        with pytest.raises(ValueError):
            EvalConfig(max_new_tokens=0)


class TestCLIIntegration:
    def test_cli_dry_run_pipeline(self, tmp_path: Path) -> None:
        exit_code = cli_main(["run", "--dry-run", "--output-dir", str(tmp_path)])
        assert exit_code == 0

        comp_csv = tmp_path / "comparison_summary.csv"
        comp_json = tmp_path / "comparison_summary.json"
        assert comp_csv.exists()
        assert comp_json.exists()
        assert (tmp_path / "base_eval_Qwen_Qwen2.5-0.5B-Instruct_dryrun.csv").exists()
        assert (tmp_path / "ft_eval_Qwen_Qwen2.5-0.5B-Instruct_dryrun.csv").exists()
        assert (tmp_path / "final_adapter_dryrun" / "dry_run_marker.txt").exists()
        assert not (tmp_path / "final_adapter").exists()

        payload = json.loads(comp_json.read_text(encoding="utf-8"))
        assert payload["fine_tuned"]["accuracy"] >= payload["base"]["accuracy"]
        assert payload["fine_tuned"]["rouge1"] >= payload["base"]["rouge1"]

    def test_legacy_run_pipeline_wrapper(self, tmp_path: Path) -> None:
        script = Path(__file__).resolve().parent.parent / "run_pipeline.py"
        result = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--output_dir", str(tmp_path)],
            cwd=tmp_path,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "comparison_summary.csv").exists()

    def test_legacy_run_pipeline_wrapper_version(self) -> None:
        script = Path(__file__).resolve().parent.parent / "run_pipeline.py"
        result = subprocess.run(
            [sys.executable, str(script), "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "llm-domain-tune" in result.stdout

    def test_cli_eval_and_compare_subcommands(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        base_csv = tmp_path / "nested" / "base.csv"
        ft_csv = tmp_path / "nested" / "ft.csv"
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()

        assert cli_main(["eval", "--dry-run", "--output-csv", str(base_csv)]) == 0
        out = capsys.readouterr().out
        assert "Dry-run Evaluation Results" in out
        assert str(base_csv) in out
        assert (
            cli_main(
                [
                    "eval",
                    "--dry-run",
                    "--adapter-path",
                    str(adapter_dir),
                    "--output-csv",
                    str(ft_csv),
                ]
            )
            == 0
        )
        assert (
            cli_main(
                [
                    "compare",
                    "--base-csv",
                    str(base_csv),
                    "--ft-csv",
                    str(ft_csv),
                    "--output-dir",
                    str(tmp_path / "report"),
                ]
            )
            == 0
        )
        assert (tmp_path / "report" / "comparison_summary.json").exists()
