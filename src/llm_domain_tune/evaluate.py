"""Model evaluation engine with lazy ML imports and offline dry-run support."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from llm_domain_tune.config import EvalConfig
from llm_domain_tune.data import format_sample, get_builtin_mock_samples, get_pubmed_qa_dataset
from llm_domain_tune.metrics import RougeEvaluator, compute_classification_metrics
from llm_domain_tune.parsing import parse_response


def _parse_version_tuple(version: str) -> tuple[int, ...]:
    """Extract leading numeric version components from a PEP 440 version string."""
    parts: list[int] = []
    for token in version.split(".")[:3]:
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _from_pretrained_with_dtype(
    model_cls: Any,
    model_id: str,
    dtype: Any,
    **kwargs: Any,
) -> Any:
    """Load a Hugging Face model using dtype (>=4.56) or torch_dtype (<4.56)."""
    import transformers

    version = _parse_version_tuple(getattr(transformers, "__version__", "0.0.0"))
    if version >= (4, 56):
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype
    return model_cls.from_pretrained(model_id, **kwargs)


def _resolve_model_device(model: Any, fallback_device: str | None) -> Any:
    get_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_embeddings):
        embeddings = get_embeddings()
        weight = getattr(embeddings, "weight", None)
        emb_device = getattr(weight, "device", None)
        if emb_device is not None and str(emb_device) != "meta":
            return emb_device
    model_device = getattr(model, "device", None)
    if model_device is not None and str(model_device) != "meta":
        return model_device
    return fallback_device


def evaluate_model(
    model: Any,
    tokenizer: Any,
    dataset: Iterable[Mapping[str, Any]],
    device: str | None = None,
    desc: str = "Evaluating",
    max_new_tokens: int = 256,
    show_progress: bool = True,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Run inference on a formatted PubMedQA dataset and compute accuracy, macro-F1, and ROUGE."""
    scorer = RougeEvaluator(use_stemmer=True)
    target_device = _resolve_model_device(model, device)
    results: list[dict[str, Any]] = []

    try:
        import torch

        no_grad_ctx: Any = torch.inference_mode
    except ImportError:
        from contextlib import nullcontext

        no_grad_ctx = nullcontext

    iterator: Iterable[Mapping[str, Any]] = tqdm(dataset, desc=desc) if show_progress else dataset

    for sample in iterator:
        messages_eval = sample["messages"][:-1]
        prompt = tokenizer.apply_chat_template(
            messages_eval,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        if target_device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(target_device)

        input_ids = inputs["input_ids"] if isinstance(inputs, Mapping) else inputs.input_ids
        prompt_len = int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else len(input_ids[0])

        with no_grad_ctx():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=(
                    getattr(tokenizer, "pad_token_id", None)
                    if getattr(tokenizer, "pad_token_id", None) is not None
                    else getattr(tokenizer, "eos_token_id", None)
                ),
            )

        generated_ids = outputs[0][prompt_len:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        pred_decision, pred_explanation = parse_response(generated_text)
        gold_decision = str(sample["final_decision"]).lower().strip()
        gold_explanation = str(sample["long_answer"])

        r_scores = scorer.score(gold_explanation, pred_explanation)
        is_correct = pred_decision == gold_decision

        results.append(
            {
                "question": sample["question"],
                "gold_decision": gold_decision,
                "pred_decision": pred_decision,
                "is_correct": is_correct,
                "gold_explanation": gold_explanation,
                "pred_explanation": pred_explanation,
                "rouge1": r_scores["rouge1"],
                "rougeL": r_scores["rougeL"],
            }
        )

    df_results = pd.DataFrame(results)
    if results:
        cls_metrics = compute_classification_metrics(
            [r["gold_decision"] for r in results],
            [r["pred_decision"] for r in results],
        )
        avg_rouge1 = sum(float(r["rouge1"]) for r in results) / len(results)
        avg_rouge_l = sum(float(r["rougeL"]) for r in results) / len(results)
    else:
        cls_metrics = {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "unknown_rate": 0.0,
        }
        avg_rouge1 = 0.0
        avg_rouge_l = 0.0

    metrics: dict[str, float] = {
        "accuracy": cls_metrics["accuracy"],
        "macro_f1": cls_metrics["macro_f1"],
        "rouge1": avg_rouge1,
        "rougeL": avg_rouge_l,
        "unknown_rate": cls_metrics["unknown_rate"],
    }
    return metrics, df_results


def run_dry_run_evaluation(
    output_csv: Path | None = None,
    *,
    is_finetuned: bool = False,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Run deterministic offline evaluation on built-in PubMedQA samples (no GPU/network)."""
    samples = [format_sample(item) for item in get_builtin_mock_samples()]
    scorer = RougeEvaluator(use_stemmer=True)
    results: list[dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        gold_decision = sample["final_decision"]
        gold_explanation = sample["long_answer"]

        if is_finetuned:
            raw_output = f"Answer: {gold_decision}\n\nExplanation:\n{gold_explanation}"
        else:
            # Deterministic baseline simulation: gets half right with shorter explanation
            pred = gold_decision if idx % 2 == 0 else "maybe"
            short_expl = " ".join(gold_explanation.split()[:8])
            raw_output = f"Answer: {pred}\n\nExplanation:\n{short_expl}"

        pred_decision, pred_explanation = parse_response(raw_output)
        r_scores = scorer.score(gold_explanation, pred_explanation)

        results.append(
            {
                "question": sample["question"],
                "gold_decision": gold_decision,
                "pred_decision": pred_decision,
                "is_correct": pred_decision == gold_decision,
                "gold_explanation": gold_explanation,
                "pred_explanation": pred_explanation,
                "rouge1": r_scores["rouge1"],
                "rougeL": r_scores["rougeL"],
            }
        )

    df_results = pd.DataFrame(results)
    cls_metrics = compute_classification_metrics(
        [r["gold_decision"] for r in results],
        [r["pred_decision"] for r in results],
    )
    metrics: dict[str, float] = {
        "accuracy": cls_metrics["accuracy"],
        "macro_f1": cls_metrics["macro_f1"],
        "rouge1": sum(float(r["rouge1"]) for r in results) / len(results),
        "rougeL": sum(float(r["rougeL"]) for r in results) / len(results),
        "unknown_rate": cls_metrics["unknown_rate"],
    }

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df_results.to_csv(output_csv, index=False)

    return metrics, df_results


def run_evaluation(config: EvalConfig) -> tuple[dict[str, float], pd.DataFrame]:
    """Run model evaluation from an EvalConfig, saving detailed CSV results if requested."""
    if config.dry_run:
        return run_dry_run_evaluation(
            output_csv=config.output_csv,
            is_finetuned=config.adapter_path is not None,
        )

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            'Model evaluation requires ML dependencies. Install them with: pip install -e ".[ml]"'
        ) from exc

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    print(f"Using device: {device}")

    print(f"Loading tokenizer: {config.base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if has_cuda:
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        model_dtype = torch.float32

    print(f"Loading model: {config.base_model_id} (dtype={model_dtype})")
    model = _from_pretrained_with_dtype(
        AutoModelForCausalLM,
        config.base_model_id,
        dtype=model_dtype,
        device_map="auto" if has_cuda else None,
    )

    if config.adapter_path is not None:
        adapter_config = config.adapter_path / "adapter_config.json"
        if not adapter_config.is_file():
            raise FileNotFoundError(
                f"Expected PEFT adapter config at {adapter_config}. "
                "Verify --adapter-path points to a trained LoRA adapter directory."
            )
        print(f"Loading PEFT adapter weights from: {config.adapter_path}")
        model = PeftModel.from_pretrained(model, str(config.adapter_path))

    model.eval()

    print("Loading test dataset...")
    dataset_dict = get_pubmed_qa_dataset(mock=config.mock, seed=config.seed)
    test_dataset = dataset_dict["test"]
    print(f"Loaded {len(test_dataset)} test samples.")

    metrics, df_results = evaluate_model(
        model,
        tokenizer,
        test_dataset,
        device=device,
        desc="Running Eval",
        max_new_tokens=config.max_new_tokens,
    )

    print("\n" + "=" * 44)
    print(f"Evaluation Results (Adapter: {config.adapter_path is not None}):")
    print(f"Decision Classification Accuracy: {metrics['accuracy']:.4f}")
    print(f"Decision Macro-F1:                {metrics['macro_f1']:.4f}")
    print(f"Explanation Average ROUGE-1:      {metrics['rouge1']:.4f}")
    print(f"Explanation Average ROUGE-L:      {metrics['rougeL']:.4f}")
    print("=" * 44 + "\n")

    if config.output_csv is not None:
        config.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df_results.to_csv(config.output_csv, index=False)
        print(f"Detailed predictions saved to: {config.output_csv}")

    return metrics, df_results
