"""In-process end-to-end orchestration for baseline eval, fine-tuning, FT eval, and comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from llm_domain_tune.comparison import save_comparison_outputs
from llm_domain_tune.config import EvalConfig, PipelineConfig, TrainConfig, slugify_model_id
from llm_domain_tune.evaluate import run_evaluation
from llm_domain_tune.train import run_training


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Orchestrate baseline evaluation, fine-tuning, fine-tuned evaluation, and comparison."""
    model_id = config.resolved_model_id
    model_slug = slugify_model_id(model_id)
    mode_tag = config.mode_tag

    config.output_dir.mkdir(parents=True, exist_ok=True)
    base_csv = config.output_dir / f"base_eval_{model_slug}_{mode_tag}.csv"
    ft_csv = config.output_dir / f"ft_eval_{model_slug}_{mode_tag}.csv"
    adapter_dir = config.output_dir / (
        "final_adapter_dryrun" if config.dry_run else "final_adapter"
    )

    print("=" * 60)
    print("STARTING PUBMEDQA LLM FINE-TUNING PIPELINE")
    print(f"Model:            {model_id}")
    print(f"Mode:             {mode_tag}")
    print(f"Epochs:           {config.epochs}")
    print(f"Output Directory: {config.output_dir}")
    print("=" * 60)

    # Step 1: Base Model Evaluation
    print("\n--- STEP 1: Evaluating Base Model (Baseline) ---")
    if base_csv.exists() and not config.force:
        print(f"Base evaluation results found at {base_csv}. Skipping (use --force to rerun).")
    else:
        run_evaluation(
            EvalConfig(
                base_model_id=model_id,
                adapter_path=None,
                output_csv=base_csv,
                mock=config.mock,
                dry_run=config.dry_run,
                seed=config.seed,
            )
        )

    # Step 2: Fine-Tuning
    print("\n--- STEP 2: Fine-Tuning Model with QLoRA/LoRA ---")
    if config.dry_run:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "dry_run_marker.txt").write_text(
            "Dry-run placeholder adapter (no GPU training performed).\n",
            encoding="utf-8",
        )
        print(f"Dry-run mode active: skipped GPU training, created {adapter_dir}.")
    else:
        adapter_dir = run_training(
            TrainConfig(
                model_id=model_id,
                output_dir=config.output_dir,
                epochs=config.epochs,
                batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                lora_r=config.lora_r,
                lora_alpha=config.lora_alpha,
                mock=config.mock,
                quantize=config.quantize,
                use_wandb=config.use_wandb,
                seed=config.seed,
            )
        )

    # Step 3: Fine-Tuned Model Evaluation
    print("\n--- STEP 3: Evaluating Fine-Tuned Model ---")
    run_evaluation(
        EvalConfig(
            base_model_id=model_id,
            adapter_path=adapter_dir,
            output_csv=ft_csv,
            mock=config.mock,
            dry_run=config.dry_run,
            seed=config.seed,
        )
    )

    # Step 4: Comparison Summary
    print("\n--- STEP 4: Pipeline Comparison Summary ---")
    df_comparison, comparison_csv, comparison_json = save_comparison_outputs(
        base_csv=base_csv,
        ft_csv=ft_csv,
        output_dir=config.output_dir,
    )
    print(df_comparison.to_string(index=False))
    print(f"\nComparison CSV saved to:  {comparison_csv}")
    print(f"Comparison JSON saved to: {comparison_json}")
    print("\nPipeline execution completed successfully!")

    return {
        "model_id": model_id,
        "mode": mode_tag,
        "base_csv": Path(base_csv),
        "ft_csv": Path(ft_csv),
        "adapter_dir": Path(adapter_dir),
        "comparison_csv": comparison_csv,
        "comparison_json": comparison_json,
    }
