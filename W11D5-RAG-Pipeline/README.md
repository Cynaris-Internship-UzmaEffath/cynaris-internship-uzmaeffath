# W11D5 — Tracked and Evaluated RAG Pipeline

## Objective
Build a local RAG pipeline with retrieval orchestration, non-LLM evaluation, and experiment tracking.

## Technologies
- LangGraph: retrieval and evaluation workflow orchestration.
- ChromaDB: persistent vector storage.
- TF-IDF: local document embeddings.
- Ragas 0.4.3: NonLLMContextRecall and NonLLMContextPrecisionWithReference.
- MLflow: experiment parameters, aggregate metrics, and result artifact tracking.

## Workflow
1. Load the ten-question W11D4 evaluation dataset.
2. Load the source PDFs and split them into chunks.
3. Index chunks in a separate W11D5 Chroma collection.
4. Select a reference passage from each expected source PDF using TF-IDF similarity to the reference answer.
5. Use LangGraph to retrieve the top three passages and evaluate them with Ragas non-LLM metrics.
6. Log aggregate metrics and the evaluation result artifact in MLflow.

## Run
```powershell
python W11D5-RAG-Pipeline/run_pipeline.py
