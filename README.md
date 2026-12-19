# llm-domain-tune

[![CI Pipeline](https://github.com/arman1o1/llm-domain-tune/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/llm-domain-tune/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An end-to-end, typed Python package and CLI for fine-tuning and evaluating causal language models on biomedical QA ([PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA)) with QLoRA/LoRA, structured response parsing, and baseline-vs-fine-tuned reporting.

## Architecture

```mermaid
graph TD
    Data[PubMedQA Dataset] --> Format[Chat-Template Formatting]
    Format --> EvalBase[Evaluate Base Model]
    Format --> Train[Fine-Tune QLoRA / LoRA]
    Train --> Save[Save Adapter Weights]
    Save --> EvalFT[Evaluate Fine-Tuned Model]
    EvalBase --> Compare[Accuracy, Macro-F1 & ROUGE Comparison]
    EvalFT --> Compare
    Compare --> Output[comparison_summary.csv & .json]
```

## Project Structure

```text
├── .github/workflows/ci.yml           # Python 3.10-3.12 lint, typecheck, test & smoke CI
├── src/llm_domain_tune/
│   ├── config.py                      # Validated dataclasses for dataset, train, eval & pipeline
│   ├── data.py                        # Chat-template formatting, splits & lazy HF loader
│   ├── parsing.py                     # Hardened yes/no/maybe + explanation response parser
│   ├── metrics.py                     # Accuracy, macro-F1 & ROUGE-1/ROUGE-L metrics
│   ├── comparison.py                  # Baseline vs. fine-tuned CSV & JSON comparison builder
│   ├── train.py                       # QLoRA/LoRA SFT trainer with lazy ML imports
│   ├── evaluate.py                    # Inference engine + offline deterministic dry-run
│   ├── pipeline.py                    # In-process end-to-end orchestrator
│   └── cli.py                         # Unified `llm-domain-tune` CLI
├── tests/
│   ├── test_pipeline.py               # Data, parsing, config & CLI integration tests
│   └── test_eval_and_metrics.py       # Mocked model eval, metrics & comparison tests
├── run_pipeline.py                    # Backwards-compatible wrapper for `llm-domain-tune run`
├── pyproject.toml                     # PEP 621 packaging, optional extras, Ruff/Mypy/Pytest
└── LICENSE                            # MIT License
```

## Installation

Dependencies are split into lightweight core utilities and optional ML/CUDA extras so CPU testing and evaluation tooling install in seconds:

```bash
git clone https://github.com/arman1o1/llm-domain-tune.git
cd llm-domain-tune
uv venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
```

Install the tier you need:

```bash
# Core utilities + dev tools (CPU-only, fast CI/testing)
uv pip install -e ".[dev]"

# Full ML training & evaluation stack (PyTorch, Transformers, PEFT, TRL, Datasets)
uv pip install -e ".[ml]"

# Add 4-bit QLoRA quantization (CUDA GPU environments)
uv pip install -e ".[ml,qlora]"
```

## Usage

### Offline Smoke Test (No GPU or Downloads)

Verify the full orchestration, parsing, metrics, and CSV/JSON reporting pipeline locally on CPU:

```bash
llm-domain-tune run --dry-run --output-dir ./results
```

### Full Pipeline

```bash
# Mock mode (tiny PubMedQA subset + Qwen2.5-0.5B-Instruct)
llm-domain-tune run --mock --output-dir ./results

# Full 7B fine-tuning and evaluation
llm-domain-tune run --model-id Qwen/Qwen2.5-7B-Instruct --epochs 3 --batch-size 4 --lr 1e-4
```

The legacy root entrypoint remains supported as a thin wrapper:

```bash
python run_pipeline.py --dry-run --output-dir ./results
```

### Individual Subcommands

```bash
# Fine-tune only
llm-domain-tune train --model-id Qwen/Qwen2.5-0.5B-Instruct --epochs 1 --mock

# Evaluate base or fine-tuned adapter
llm-domain-tune eval --base-model-id Qwen/Qwen2.5-0.5B-Instruct --adapter-path ./results/final_adapter --output-csv ./results/ft_eval.csv

# Compare two existing evaluation CSV files
llm-domain-tune compare --base-csv ./results/base_eval.csv --ft-csv ./results/ft_eval.csv --output-dir ./results
```

## Development & Testing

```bash
ruff check src tests run_pipeline.py
ruff format --check src tests run_pipeline.py
mypy src run_pipeline.py
pytest
```

## License

MIT – see [LICENSE](LICENSE).
