"""Typed configuration dataclasses and shared constants for llm-domain-tune."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_MOCK_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
VALID_DECISIONS: tuple[str, ...] = ("yes", "no", "maybe")
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def slugify_model_id(model_id: str) -> str:
    """Convert a Hugging Face model ID into a filesystem-safe slug."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.strip())
    return cleaned.strip("_") or "model"


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for loading and splitting the PubMedQA dataset."""

    dataset_name: str = "qiaojin/PubMedQA"
    subset: str = "pqa_labeled"
    mock: bool = False
    mock_size: int = 20
    test_size: float = 0.1
    val_size: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        if self.mock_size < 3:
            raise ValueError("mock_size must be at least 3 to form train/val/test splits.")
        if not (0.0 < self.test_size < 1.0):
            raise ValueError("test_size must be strictly between 0 and 1.")
        if not (0.0 < self.val_size < 1.0):
            raise ValueError("val_size must be strictly between 0 and 1.")
        if self.test_size + self.val_size >= 1.0:
            raise ValueError("test_size + val_size must be strictly less than 1.0.")


@dataclass
class TrainConfig:
    """Configuration for QLoRA/LoRA SFT fine-tuning."""

    model_id: str = DEFAULT_MOCK_MODEL_ID
    output_dir: Path = field(default_factory=lambda: Path("./results"))
    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_length: int = 1024
    mock: bool = False
    quantize: bool = True
    use_wandb: bool = False
    seed: int = 42
    num_proc: int | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0):
            raise ValueError("learning_rate must be finite and > 0.")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise ValueError("lora_r and lora_alpha must be >= 1.")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError("lora_dropout must be in [0.0, 1.0).")
        if self.max_length < 64:
            raise ValueError("max_length must be >= 64.")


@dataclass
class EvalConfig:
    """Configuration for evaluating a base or LoRA-adapted causal LM."""

    base_model_id: str = DEFAULT_MOCK_MODEL_ID
    adapter_path: Path | None = None
    output_csv: Path | None = None
    mock: bool = False
    max_new_tokens: int = 256
    dry_run: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.adapter_path is not None:
            self.adapter_path = Path(self.adapter_path)
        if self.output_csv is not None:
            self.output_csv = Path(self.output_csv)
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1.")


@dataclass
class PipelineConfig:
    """Top-level configuration for the end-to-end fine-tuning and eval pipeline."""

    model_id: str | None = None
    output_dir: Path = field(default_factory=lambda: Path("./results"))
    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    mock: bool = False
    dry_run: bool = False
    force: bool = False
    quantize: bool = True
    use_wandb: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0):
            raise ValueError("learning_rate must be finite and > 0.")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise ValueError("lora_r and lora_alpha must be >= 1.")

    @property
    def resolved_model_id(self) -> str:
        """Return explicit model_id or appropriate default for mock/full mode."""
        if self.model_id:
            return self.model_id
        if self.mock or self.dry_run:
            return DEFAULT_MOCK_MODEL_ID
        return DEFAULT_BASE_MODEL_ID

    @property
    def mode_tag(self) -> str:
        """Short tag distinguishing dry-run, mock, and full artifact filenames."""
        if self.dry_run:
            return "dryrun"
        if self.mock:
            return "mock"
        return "full"
