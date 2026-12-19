"""Unified CLI entry point for llm-domain-tune."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from llm_domain_tune import __version__
from llm_domain_tune.comparison import save_comparison_outputs
from llm_domain_tune.config import (
    DEFAULT_MOCK_MODEL_ID,
    EvalConfig,
    PipelineConfig,
    TrainConfig,
)
from llm_domain_tune.evaluate import run_evaluation
from llm_domain_tune.pipeline import run_pipeline
from llm_domain_tune.train import run_training


def _add_common_pipeline_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with a tiny PubMedQA subset and smaller default model.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run an offline deterministic smoke test on built-in samples (no GPU or downloads).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run baseline evaluation even if cached CSV output already exists.",
    )
    parser.add_argument(
        "--model-id",
        "--model_id",
        dest="model_id",
        type=str,
        default=None,
        help="Hugging Face model ID (defaults to Qwen 0.5B for mock/dry-run, 7B for full).",
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=2,
        help="Per-device training batch size.",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument(
        "--lora-r",
        "--lora_r",
        dest="lora_r",
        type=int,
        default=16,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora-alpha",
        "--lora_alpha",
        dest="lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha scaling factor.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=Path,
        default=Path("./results"),
        help="Output directory for checkpoints and evaluation artifacts.",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Disable 4-bit QLoRA quantization even when CUDA is available.",
    )
    parser.add_argument(
        "--use-wandb",
        "--use_wandb",
        dest="use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser with run/train/eval/compare subcommands."""
    parser = argparse.ArgumentParser(
        prog="llm-domain-tune",
        description="Fine-tune and evaluate causal LLMs on PubMedQA with QLoRA/LoRA.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the full eval -> train -> eval pipeline.")
    _add_common_pipeline_args(run_parser)

    train_parser = subparsers.add_parser("train", help="Run QLoRA/LoRA SFT fine-tuning only.")
    train_parser.add_argument(
        "--model-id",
        "--model_id",
        dest="model_id",
        type=str,
        default=DEFAULT_MOCK_MODEL_ID,
        help="Hugging Face model ID.",
    )
    train_parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=Path,
        default=Path("./results"),
        help="Output directory for checkpoints.",
    )
    train_parser.add_argument("--epochs", type=int, default=1, help="Number of epochs.")
    train_parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=2,
        help="Batch size per device.",
    )
    train_parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    train_parser.add_argument("--lora-r", "--lora_r", dest="lora_r", type=int, default=16)
    train_parser.add_argument(
        "--lora-alpha", "--lora_alpha", dest="lora_alpha", type=int, default=32
    )
    train_parser.add_argument("--mock", action="store_true", help="Use tiny mock dataset.")
    train_parser.add_argument("--no-quantize", action="store_true", help="Disable 4-bit QLoRA.")
    train_parser.add_argument("--use-wandb", "--use_wandb", dest="use_wandb", action="store_true")
    train_parser.add_argument("--seed", type=int, default=42)

    eval_parser = subparsers.add_parser("eval", help="Evaluate a base or adapted model.")
    eval_parser.add_argument(
        "--base-model-id",
        "--base_model_id",
        dest="base_model_id",
        type=str,
        default=DEFAULT_MOCK_MODEL_ID,
        help="Base Hugging Face model ID.",
    )
    eval_parser.add_argument(
        "--adapter-path",
        "--adapter_path",
        dest="adapter_path",
        type=Path,
        default=None,
        help="Optional path to LoRA adapter weights.",
    )
    eval_parser.add_argument("--mock", action="store_true", help="Use tiny mock test split.")
    eval_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic offline evaluation without model downloads.",
    )
    eval_parser.add_argument(
        "--output-csv",
        "--output_csv",
        dest="output_csv",
        type=Path,
        default=None,
        help="Path to save detailed per-sample predictions CSV.",
    )
    eval_parser.add_argument("--max-new-tokens", type=int, default=256)
    eval_parser.add_argument("--seed", type=int, default=42)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare baseline and fine-tuned evaluation CSV files.",
    )
    compare_parser.add_argument("--base-csv", type=Path, required=True, help="Baseline eval CSV.")
    compare_parser.add_argument("--ft-csv", type=Path, required=True, help="Fine-tuned eval CSV.")
    compare_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./results"),
        help="Directory to write comparison_summary.csv and comparison_summary.json.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        run_pipeline(
            PipelineConfig(
                model_id=args.model_id,
                output_dir=args.output_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                mock=args.mock,
                dry_run=args.dry_run,
                force=args.force,
                quantize=not args.no_quantize,
                use_wandb=args.use_wandb,
                seed=args.seed,
            )
        )
        return 0

    if args.command == "train":
        run_training(
            TrainConfig(
                model_id=args.model_id,
                output_dir=args.output_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                mock=args.mock,
                quantize=not args.no_quantize,
                use_wandb=args.use_wandb,
                seed=args.seed,
            )
        )
        return 0

    if args.command == "eval":
        metrics, _ = run_evaluation(
            EvalConfig(
                base_model_id=args.base_model_id,
                adapter_path=args.adapter_path,
                output_csv=args.output_csv,
                mock=args.mock,
                max_new_tokens=args.max_new_tokens,
                dry_run=args.dry_run,
                seed=args.seed,
            )
        )
        if args.dry_run:
            print(f"Dry-run Evaluation Results (Adapter: {args.adapter_path is not None}):")
            print(f"Decision Classification Accuracy: {metrics['accuracy']:.4f}")
            print(f"Decision Macro-F1:                {metrics['macro_f1']:.4f}")
            print(f"Explanation Average ROUGE-1:      {metrics['rouge1']:.4f}")
            print(f"Explanation Average ROUGE-L:      {metrics['rougeL']:.4f}")
            if args.output_csv is not None:
                print(f"Detailed predictions saved to: {args.output_csv}")
        return 0

    if args.command == "compare":
        df_comparison, csv_path, json_path = save_comparison_outputs(
            base_csv=args.base_csv,
            ft_csv=args.ft_csv,
            output_dir=args.output_dir,
        )
        print(df_comparison.to_string(index=False))
        print(f"\nComparison CSV saved to:  {csv_path}")
        print(f"Comparison JSON saved to: {json_path}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
