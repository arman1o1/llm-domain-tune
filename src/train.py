import os
import argparse
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from data_utils import get_pubmed_qa_dataset

def main():
    parser = argparse.ArgumentParser(description="Fine-tune an LLM on PubMedQA using QLoRA/LoRA")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct", help="Hugging Face Model ID")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory for checkpoints")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per device")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--mock", action="store_true", help="Run in mock CPU mode with tiny dataset")
    parser.add_argument("--use_wandb", action="store_true", help="Enable WandB logging")
    
    args = parser.parse_args()
    
    # 1. Determine compute configuration
    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    print(f"Using device: {device}")
    
    # Configure quantization if CUDA is available and requested
    bnb_config = None
    if has_cuda:
        print("Configuring 4-bit QLoRA quantization...")
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        print("Running on CPU. Quantization disabled.")

    # 2. Load Tokenizer
    print(f"Loading tokenizer for: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    # Ensure pad_token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 3. Load Base Model
    print(f"Loading base model: {args.model_id}")
    model_kwargs = {}
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        # Load directly onto CPU or single GPU without bitsandbytes
        model_kwargs["dtype"] = torch.float32
        if has_cuda:
            model_kwargs["device_map"] = "auto"
            
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        **model_kwargs
    )
    
    if has_cuda:
        model = prepare_model_for_kbit_training(model)

    # 4. Configure LoRA
    # Target standard linear layers for LLMs
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # 5. Load and Format Datasets
    print("Loading PubMedQA dataset...")
    dataset_dict = get_pubmed_qa_dataset(mock=args.mock)
    
    def apply_chat_template(sample):
        # We need to set tokenize=False to get the formatted text string
        return {"text": tokenizer.apply_chat_template(sample["messages"], tokenize=False)}
        
    print("Applying chat template formatting...")
    train_dataset = dataset_dict["train"].map(apply_chat_template, num_proc=os.cpu_count())
    eval_dataset = dataset_dict["validation"].map(apply_chat_template, num_proc=os.cpu_count())

    # 6. Configure Training Arguments
    report_to = "wandb" if args.use_wandb else "none"
    if args.use_wandb and "WANDB_API_KEY" not in os.environ:
        print("Warning: use_wandb set but WANDB_API_KEY environment variable is not present.")
        
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=2 if has_cuda else 1,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=1 if args.mock else 10,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=has_cuda and torch.cuda.is_bf16_supported(), # use bf16 only on CUDA if supported
        fp16=has_cuda and not torch.cuda.is_bf16_supported(),
        report_to=report_to,
        remove_unused_columns=False, # SFTTrainer requires this if we use dataset_text_field
        use_cpu=(not has_cuda),
        dataset_text_field="text",
        max_length=1024,
        max_steps=1 if args.mock else -1,
    )

    # 7. Initialize SFTTrainer
    print("Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        args=training_args,
    )

    # 8. Run Training
    print("Starting training...")
    trainer.train()
    
    # 9. Save Final Adapter
    final_adapter_dir = os.path.join(args.output_dir, "final_adapter")
    print(f"Saving final fine-tuned adapter to: {final_adapter_dir}")
    trainer.model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)
    print("Training pipeline finished successfully!")

if __name__ == "__main__":
    main()
