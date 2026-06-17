# Fine-Tuning LLM for Domain-Specific Task

[![CI Pipeline](https://github.com/arman1o1/llm-domain-tune/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/llm-domain-tune/actions/workflows/ci.yml)

## Overview

This project implements an end-to-end pipeline for fine-tuning and evaluating causal language models on domain-specific biomedical questions using the PubMedQA dataset. By applying QLoRA and LoRA parameter-efficient fine-tuning techniques, the pipeline adapts base instruction models to answer complex medical queries and output structured decisions alongside detailed scientific explanations.

## Architecture

The pipeline consists of data formatting, baseline evaluation, PEFT fine-tuning, and comparative analysis:

```mermaid
graph TD
    Data[PubMedQA Dataset] --> Format[Format as Chat Template]
    Format --> EvalBase[Evaluate Base Model]
    Format --> Train[Fine-Tuning QLoRA / LoRA]
    Train --> Save[Save Trained Adapter]
    Save --> EvalFT[Evaluate Fine-Tuned Model]
    EvalBase --> Compare[Compare Decisions & Explanation ROUGE Scores]
    EvalFT --> Compare
    Compare --> Output[Save Comparison Summary CSV]
```

## Project Structure

```
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions continuous integration workflow
├── src/
│   ├── data_utils.py          # Dataset loading and chat-template formatting
│   ├── evaluate.py            # Inference engine and metric calculation (Accuracy, ROUGE)
│   └── train.py               # QLoRA/LoRA SFT fine-tuning configuration and training
├── tests/
│   └── test_pipeline.py       # Unit tests for data formatting and response parsing
├── requirements.txt           # Project package dependencies
├── run_pipeline.py            # Orchestrator script to run the entire pipeline
└── README.md                  # Project documentation
```

## Setup and Installation

### Prerequisites

* Python 3.10+
* CUDA-compatible GPU (recommended, for full 7B fine-tuning)
* [uv](https://github.com/astral-sh/uv) (recommended)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/arman1o1/llm-domain-tune.git
   cd llm-domain-tune
   ```

2. Create and activate a virtual environment:
   * Using `uv` (recommended):
     ```bash
     uv venv
     # Windows:
     .venv\Scripts\activate
     # macOS/Linux:
     source .venv/bin/activate
     ```
   * Using standard `venv`:
     ```bash
     python -m venv .venv
     # Windows:
     .venv\Scripts\Activate.ps1
     # macOS/Linux:
     source .venv/bin/activate
     ```

3. Install the dependencies:
   * Using `uv`:
     ```bash
     uv pip install -r requirements.txt
     ```
   * Using standard `pip`:
     ```bash
     pip install -r requirements.txt
     ```

## Running the Application

To run the complete fine-tuning and evaluation pipeline:

```bash
python run_pipeline.py
```

### Options

* **Mock Mode (CPU-friendly)**: Run with a tiny subset of the dataset and a smaller model to verify the pipeline structure on CPU:
  ```bash
  python run_pipeline.py --mock
  ```

* **Custom Model**: Specify a custom Hugging Face model ID:
  ```bash
  python run_pipeline.py --model_id Qwen/Qwen2.5-7B-Instruct
  ```

* **Training Hyperparameters**:
  ```bash
  python run_pipeline.py --epochs 3 --batch_size 4 --lr 1e-4
  ```

## Testing

To run the unit tests locally:

```bash
python -m unittest discover -s tests
```
