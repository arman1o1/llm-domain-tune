"""QLoRA/LoRA SFT fine-tuning engine with lazy ML imports and safe defaults."""

from __future__ import annotations

import importlib.util
import inspect
import os
from pathlib import Path
from typing import Any

from llm_domain_tune.config import DEFAULT_LORA_TARGET_MODULES, TrainConfig
from llm_domain_tune.data import get_pubmed_qa_dataset
from llm_domain_tune.evaluate import _from_pretrained_with_dtype


def resolve_num_proc(dataset_len: int, requested: int | None = None) -> int | None:
    """Choose a safe multiprocessing worker count for Dataset.map."""
    if requested is not None:
        return max(1, requested)
    if dataset_len < 64:
        return None
    cpu_count = os.cpu_count() or 1
    return min(4, cpu_count)


def run_training(config: TrainConfig) -> Path:
    """Run QLoRA/LoRA SFT fine-tuning on PubMedQA and save the trained adapter."""
    try:
        import torch
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise ImportError(
            "Fine-tuning requires ML dependencies. "
            'Install them with: pip install -e ".[ml]" (and ".[qlora]" for 4-bit QLoRA).'
        ) from exc

    has_cuda = torch.cuda.is_available()
    has_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    device = "cuda" if has_cuda else "cpu"
    print(f"Using device: {device}")

    bnb_config = None
    if has_cuda and config.quantize:
        if importlib.util.find_spec("bitsandbytes") is None:
            raise ImportError(
                "4-bit QLoRA quantization requires 'bitsandbytes'. "
                'Install it with: uv pip install -e ".[qlora]" (or pass --no-quantize).'
            )
        print("Configuring 4-bit QLoRA quantization...")
        compute_dtype = torch.bfloat16 if has_bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        print("Quantization disabled (CPU mode or --no-quantize).")

    print(f"Loading tokenizer for: {config.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"Loading base model: {config.model_id}")
    if bnb_config is not None:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        if getattr(model, "config", None) is not None:
            model.config.use_cache = False
    else:
        model_dtype = (torch.bfloat16 if has_bf16 else torch.float16) if has_cuda else torch.float32
        model = _from_pretrained_with_dtype(
            AutoModelForCausalLM,
            config.model_id,
            dtype=model_dtype,
            device_map="auto" if has_cuda else None,
        )

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=list(DEFAULT_LORA_TARGET_MODULES),
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    print("Loading PubMedQA dataset...")
    dataset_dict = get_pubmed_qa_dataset(mock=config.mock, seed=config.seed)

    def apply_chat_template(sample: dict[str, Any]) -> dict[str, str]:
        return {"text": tokenizer.apply_chat_template(sample["messages"], tokenize=False)}

    print("Applying chat template formatting...")
    if os.name == "nt":
        # Avoid Windows spawn pickling failures when closure captures tokenizer.
        train_proc = None
        val_proc = None
    else:
        train_proc = resolve_num_proc(len(dataset_dict["train"]), config.num_proc)
        val_proc = resolve_num_proc(len(dataset_dict["validation"]), config.num_proc)
    train_dataset = dataset_dict["train"].map(apply_chat_template, num_proc=train_proc)
    eval_dataset = dataset_dict["validation"].map(apply_chat_template, num_proc=val_proc)

    report_to = "wandb" if config.use_wandb else "none"
    if config.use_wandb and "WANDB_API_KEY" not in os.environ:
        print("Warning: use_wandb set but WANDB_API_KEY environment variable is not present.")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(config.output_dir),
        "num_train_epochs": config.epochs,
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": 2 if has_cuda else 1,
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": "cosine",
        "logging_steps": 1 if config.mock else 10,
        "eval_strategy": "no" if config.mock else "epoch",
        "save_strategy": "no" if config.mock else "epoch",
        "bf16": has_bf16,
        "fp16": has_cuda and not has_bf16,
        "report_to": report_to,
        "remove_unused_columns": False,
        "use_cpu": (not has_cuda),
        "dataset_text_field": "text",
        "max_steps": 1 if config.mock else -1,
        "seed": config.seed,
    }
    if "warmup_ratio" in sft_params:
        sft_kwargs["warmup_ratio"] = 0.03
    else:
        sft_kwargs["warmup_steps"] = 0.03
    if "max_length" in sft_params:
        sft_kwargs["max_length"] = config.max_length
    else:
        sft_kwargs["max_seq_length"] = config.max_length

    training_args = SFTConfig(**sft_kwargs)

    print("Initializing SFTTrainer...")
    trainer_sig = inspect.signature(SFTTrainer.__init__)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": lora_config,
        "args": training_args,
    }
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    print("Starting training...")
    trainer.train()

    final_adapter_dir = config.output_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving final fine-tuned adapter to: {final_adapter_dir}")
    trainer.model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))
    print("Training pipeline finished successfully!")
    return final_adapter_dir
