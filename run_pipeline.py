import os
import sys
import subprocess
import argparse
import pandas as pd

def run_cmd(args_list):
    """Helper function to run a command with output streaming."""
    print(f"\nRunning command: {' '.join(args_list)}")
    result = subprocess.run([sys.executable] + args_list, check=True)
    return result

def main():
    parser = argparse.ArgumentParser(description="Orchestrate PubMedQA Fine-Tuning and Evaluation Pipeline")
    parser.add_argument("--mock", action="store_true", help="Run in mock CPU mode (default: False if model_id is specified)")
    parser.add_argument("--model_id", type=str, default=None, help="HF model ID to use (defaults to Qwen 0.5B for mock, 7B for full)")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs to train")
    parser.add_argument("--batch_size", type=int, default=2, help="Training batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
    
    args = parser.parse_args()

    # Determine mock status and model defaults
    if args.model_id is None:
        if args.mock:
            args.model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        else:
            # If mock is not set, default to the full Qwen 7B model
            args.model_id = "Qwen/Qwen2.5-7B-Instruct"
    
    print("="*60)
    print("STARTING PUBMEDQA LLM FINE-TUNING PIPELINE")
    print(f"Model: {args.model_id}")
    print(f"Mock Mode: {args.mock}")
    print(f"Epochs: {args.epochs}")
    print(f"Output Directory: {args.output_dir}")
    print("="*60)
    
    # 1. Step 1: Base Model Evaluation
    print("\n--- STEP 1: Evaluating Base Model (Baseline) ---")
    model_slug = args.model_id.replace("/", "_").replace("\\", "_")
    base_csv = os.path.join(args.output_dir, f"base_eval_{model_slug}.csv")
    os.makedirs(args.output_dir, exist_ok=True)
    
    if os.path.exists(base_csv):
        print(f"Base evaluation results found at {base_csv}. Skipping evaluation.")
    else:
        base_eval_args = [
            "src/evaluate.py",
            "--base_model_id", args.model_id,
            "--output_csv", base_csv
        ]
        if args.mock:
            base_eval_args.append("--mock")
            
        try:
            run_cmd(base_eval_args)
        except Exception as e:
            print(f"Error during base evaluation: {e}")
            sys.exit(1)
        
    # 2. Step 2: Fine-Tuning
    print("\n--- STEP 2: Fine-Tuning Model with QLoRA/LoRA ---")
    train_args = [
        "src/train.py",
        "--model_id", args.model_id,
        "--output_dir", args.output_dir,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr)
    ]
    if args.mock:
        train_args.append("--mock")
        
    try:
        run_cmd(train_args)
    except Exception as e:
        print(f"Error during training: {e}")
        sys.exit(1)
        
    # 3. Step 3: Fine-Tuned Model Evaluation
    print("\n--- STEP 3: Evaluating Fine-Tuned Model ---")
    ft_csv = os.path.join(args.output_dir, "ft_eval.csv")
    adapter_path = os.path.join(args.output_dir, "final_adapter")
    
    ft_eval_args = [
        "src/evaluate.py",
        "--base_model_id", args.model_id,
        "--adapter_path", adapter_path,
        "--output_csv", ft_csv
    ]
    if args.mock:
        ft_eval_args.append("--mock")
        
    try:
        run_cmd(ft_eval_args)
    except Exception as e:
        print(f"Error during fine-tuned evaluation: {e}")
        sys.exit(1)
        
    # 4. Step 4: Compare Results
    print("\n--- STEP 4: Pipeline Comparison Summary ---")
    
    # Read metrics from command outputs or calculate from CSVs
    if os.path.exists(base_csv) and os.path.exists(ft_csv):
        df_base = pd.read_csv(base_csv)
        df_ft = pd.read_csv(ft_csv)
        
        # Calculate final metrics from logs
        def get_stats(df):
            total = len(df)
            correct = df["is_correct"].sum() if "is_correct" in df else 0
            acc = correct / total if total > 0 else 0
            r1 = df["rouge1"].mean() if "rouge1" in df else 0
            rl = df["rougeL"].mean() if "rougeL" in df else 0
            return acc, r1, rl
            
        b_acc, b_r1, b_rl = get_stats(df_base)
        f_acc, f_r1, f_rl = get_stats(df_ft)
        
        comparison_data = {
            "Metric": ["Decision Accuracy", "Explanation ROUGE-1", "Explanation ROUGE-L"],
            "Base Model": [f"{b_acc:.4f}", f"{b_r1:.4f}", f"{b_rl:.4f}"],
            "Fine-Tuned Model": [f"{f_acc:.4f}", f"{f_r1:.4f}", f"{f_rl:.4f}"],
            "Improvement": [f"{f_acc - b_acc:+.4f}", f"{f_r1 - b_r1:+.4f}", f"{f_rl - b_rl:+.4f}"]
        }
        df_comparison = pd.DataFrame(comparison_data)
        
        print(df_comparison.to_string(index=False))
        
        comparison_csv = os.path.join(args.output_dir, "comparison_summary.csv")
        df_comparison.to_csv(comparison_csv, index=False)
        print(f"\nComparison summary saved to: {comparison_csv}")
    else:
        print("Error: Evaluation CSV outputs not found.")
        
    print("\nPipeline execution completed successfully!")

if __name__ == "__main__":
    main()
