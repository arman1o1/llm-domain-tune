import os
from datasets import load_dataset, DatasetDict, Dataset

def format_sample(item):
    """
    Formats a single PubMedQA sample into a conversation structure compatible
    with Hugging Face's tokenizer chat template.
    """
    # Reconstruct abstract context
    context_list = item.get("context", {}).get("contexts", [])
    context_text = "\n".join(context_list)
    question = item.get("question", "")
    final_decision = item.get("final_decision", "")
    long_answer = item.get("long_answer", "")

    system_content = (
        "You are an expert biomedical research assistant. Analyze the provided abstract context "
        "and answer the user's question with either 'yes', 'no', or 'maybe', and then provide a detailed explanation."
    )
    
    user_content = f"Context:\n{context_text}\n\nQuestion:\n{question}"
    
    assistant_content = f"Answer: {final_decision}\n\nExplanation:\n{long_answer}"
    
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]
    
    return {
        "messages": messages,
        "final_decision": final_decision,
        "long_answer": long_answer,
        "question": question,
        "context_text": context_text
    }

def get_pubmed_qa_dataset(mock=False, test_size=0.1, val_size=0.1):
    """
    Loads pubmed_qa dataset and returns formatted DatasetDict splits.
    """
    # Load labeled pubmed_qa dataset
    dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled")["train"]
    
    if mock:
        # For mock training / testing, select a tiny subset
        dataset = dataset.select(range(min(20, len(dataset))))
        # Make splits smaller but valid
        train_test = dataset.train_test_split(test_size=0.2, seed=42)
        train_val = train_test["train"].train_test_split(test_size=0.2, seed=42)
        
        split_dict = DatasetDict({
            "train": train_val["train"],
            "validation": train_val["test"],
            "test": train_test["test"]
        })
    else:
        # Standard splits
        train_test = dataset.train_test_split(test_size=test_size + val_size, seed=42)
        # Calculate ratio of validation within the remaining split
        val_ratio = val_size / (test_size + val_size)
        val_test = train_test["test"].train_test_split(test_size=1.0 - val_ratio, seed=42)
        
        split_dict = DatasetDict({
            "train": train_test["train"],
            "validation": val_test["train"],
            "test": val_test["test"]
        })
        
    # Apply formatting to all splits
    formatted_splits = {}
    for name, split in split_dict.items():
        formatted_list = [format_sample(x) for x in split]
        # Recreate as HF Dataset
        formatted_splits[name] = Dataset.from_list(formatted_list)
        
    return DatasetDict(formatted_splits)

if __name__ == "__main__":
    # Quick sanity check
    ds = get_pubmed_qa_dataset(mock=True)
    print("Train dataset size:", len(ds["train"]))
    print("Sample keys:", ds["train"][0].keys())
    print("First message roles:", [m["role"] for m in ds["train"][0]["messages"]])
