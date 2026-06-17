import os
import argparse
import re
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from rouge_score import rouge_scorer
from data_utils import get_pubmed_qa_dataset

def parse_response(text):
    """
    Robustly parses the final decision and explanation from the model output.
    """
    text_lower = text.lower().strip()
    
    # 1. Parse decision
    decision = "unknown"
    # Try looking for "answer: yes/no/maybe"
    match = re.search(r"\banswer:\s*(yes|no|maybe)\b", text_lower)
    if match:
        decision = match.group(1)
    else:
        # Fallback to finding the first occurrence of yes/no/maybe
        match_first = re.search(r"\b(yes|no|maybe)\b", text_lower)
        if match_first:
            decision = match_first.group(1)
            
    # 2. Parse explanation
    explanation = ""
    match_expl = re.search(r"explanation:\s*(.*)", text, re.DOTALL | re.IGNORECASE)
    if match_expl:
        explanation = match_expl.group(1).strip()
    else:
        # Fallback: remove answer prefix if present, otherwise use entire text
        explanation = re.sub(r"^answer:\s*(yes|no|maybe)\s*", "", text, flags=re.IGNORECASE).strip()
        
    return decision, explanation

def evaluate_model(model, tokenizer, dataset, device, desc="Evaluating"):
    """
    Runs inference on the dataset and calculates metrics.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    results = []
    
    correct_decisions = 0
    total_valid = 0
    
    for sample in tqdm(dataset, desc=desc):
        # Construct prompt containing only system and user message
        messages_eval = sample["messages"][:-1]
        
        prompt = tokenizer.apply_chat_template(messages_eval, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
            
        generated_ids = outputs[0][inputs.input_ids.shape[-1]:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        pred_decision, pred_explanation = parse_response(generated_text)
        gold_decision = sample["final_decision"].lower().strip()
        gold_explanation = sample["long_answer"]
        
        # Calculate ROUGE scores for the explanation
        r_scores = scorer.score(gold_explanation, pred_explanation)
        
        is_correct = (pred_decision == gold_decision)
        if gold_decision in ["yes", "no", "maybe"]:
            total_valid += 1
            if is_correct:
                correct_decisions += 1
                
        results.append({
            "question": sample["question"],
            "gold_decision": gold_decision,
            "pred_decision": pred_decision,
            "is_correct": is_correct,
            "gold_explanation": gold_explanation,
            "pred_explanation": pred_explanation,
            "rouge1": r_scores["rouge1"].fmeasure,
            "rougeL": r_scores["rougeL"].fmeasure,
        })
        
    accuracy = correct_decisions / total_valid if total_valid > 0 else 0.0
    avg_rouge1 = sum(r["rouge1"] for r in results) / len(results) if results else 0.0
    avg_rougeL = sum(r["rougeL"] for r in results) / len(results) if results else 0.0
    
    metrics = {
        "accuracy": accuracy,
        "rouge1": avg_rouge1,
        "rougeL": avg_rougeL,
    }
    
    return metrics, pd.DataFrame(results)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Base vs. Fine-Tuned Model on PubMedQA")
    parser.add_argument("--base_model_id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct", help="Base Model HF ID")
    parser.add_argument("--adapter_path", type=str, default=None, help="Path to LoRA adapter weights (optional)")
    parser.add_argument("--mock", action="store_true", help="Run with tiny mock test dataset")
    parser.add_argument("--output_csv", type=str, default=None, help="Save detailed predictions to CSV path")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 1. Load tokenizer
    print(f"Loading tokenizer: {args.base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    # 2. Load model
    print(f"Loading model: {args.base_model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        dtype=torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )
    
    if args.adapter_path:
        print(f"Loading PEFT adapter weights from: {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        
    model.eval()
    
    # 3. Load dataset
    print("Loading test dataset...")
    dataset_dict = get_pubmed_qa_dataset(mock=args.mock)
    test_dataset = dataset_dict["test"]
    print(f"Loaded {len(test_dataset)} test samples.")
    
    # 4. Run evaluation
    metrics, df_results = evaluate_model(model, tokenizer, test_dataset, device, desc="Running Eval")
    
    print("\n" + "="*40)
    print(f"Evaluation Results (Adapter: {args.adapter_path is not None}):")
    print(f"Decision Classification Accuracy: {metrics['accuracy']:.4f}")
    print(f"Explanation Average ROUGE-1: {metrics['rouge1']:.4f}")
    print(f"Explanation Average ROUGE-L: {metrics['rougeL']:.4f}")
    print("="*40 + "\n")
    
    if args.output_csv:
        df_results.to_csv(args.output_csv, index=False)
        print(f"Detailed predictions saved to: {args.output_csv}")

if __name__ == "__main__":
    main()
