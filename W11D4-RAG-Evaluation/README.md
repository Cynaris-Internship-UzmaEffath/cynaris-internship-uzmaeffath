# W11D4 — RAG Evaluation with Ragas

## Objective
Build and evaluate a local retrieval pipeline over five PDF documents using a 10-question reference dataset, compare retrieval configurations, and track experiments with MLflow.

## Architecture
- PDF loading: LangChain PyPDFLoader
- Chunking: RecursiveCharacterTextSplitter
- Local vectorization: scikit-learn TF-IDF
- Vector database: ChromaDB
- Experiment tracking: MLflow
- Evaluation dataset: 10 question/reference/source records

## Baseline and comparison

| Configuration | Chunk size | Overlap | Top-k | Expected-source recall |
|---|---:|---:|---:|---:|
| Baseline | 500 | 80 | 3 | 1.0000 |
| Comparison | 500 | 80 | 5 | 1.0000 |

Both configurations retrieved the expected source PDF for all 10 questions. The selected configuration is k=3 because k=5 did not improve expected-source recall and retrieves more context.

## Run commands

From the repository root with the virtual environment activated:

```powershell
python -m unittest discover -s W11D4-RAG-Evaluation/tests -v
python W11D4-RAG-Evaluation/run_evaluation.py
python W11D4-RAG-Evaluation/log_comparison.py
