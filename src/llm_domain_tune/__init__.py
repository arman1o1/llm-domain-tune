"""End-to-end QLoRA/LoRA fine-tuning and evaluation pipeline for biomedical QA."""

from llm_domain_tune.comparison import build_comparison_summary, summarize_eval_df
from llm_domain_tune.config import (
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_MOCK_MODEL_ID,
    VALID_DECISIONS,
    DatasetConfig,
    EvalConfig,
    PipelineConfig,
    TrainConfig,
    slugify_model_id,
)
from llm_domain_tune.data import format_sample, get_pubmed_qa_dataset, split_samples
from llm_domain_tune.metrics import EvalMetrics, compute_classification_metrics, compute_rouge_pair
from llm_domain_tune.parsing import ParsedResponse, parse_response

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_BASE_MODEL_ID",
    "DEFAULT_MOCK_MODEL_ID",
    "DatasetConfig",
    "EvalConfig",
    "EvalMetrics",
    "ParsedResponse",
    "PipelineConfig",
    "TrainConfig",
    "VALID_DECISIONS",
    "__version__",
    "build_comparison_summary",
    "compute_classification_metrics",
    "compute_rouge_pair",
    "format_sample",
    "get_pubmed_qa_dataset",
    "parse_response",
    "slugify_model_id",
    "split_samples",
    "summarize_eval_df",
]
