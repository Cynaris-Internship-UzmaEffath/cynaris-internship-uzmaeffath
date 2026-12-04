# W10D5 — Stateful Customer Support Agent

## 1. Overview

A local, stateful customer support workflow built with CrewAI, LangGraph, SQLite, MLflow, and Ragas-compatible evaluation data preparation.

The application classifies customer requests, retrieves relevant knowledge, generates support responses, assigns ticket IDs, and retains conversation history across turns.

## 2. Architecture

1. **Classification:** Categorizes refund, payment, order, account, and general requests.
2. **Knowledge retrieval:** Retrieves the matching entry from a local knowledge base.
3. **CrewAI response generation:** Uses a custom deterministic `BaseLLM` implementation. No external LLM API or Ollama is required.
4. **LangGraph workflow:** Connects classification, retrieval, and response nodes.
5. **SQLite persistence:** Stores LangGraph checkpoints using customer thread IDs.
6. **MLflow:** Records experiment parameters and offline evaluation metrics.
7. **Evaluation:** Prepares Ragas `SingleTurnSample` data and reports deterministic classification and context-grounding checks.

## 3. Technologies

- Python 3.11
- CrewAI
- LangGraph
- SQLite
- MLflow
- Ragas 0.4.3
- pytest

## 4. Project Structure

```text
W10D5-Stateful-Customer-Support-Agent/
├── support_agent.py
├── evaluation.py
├── tests/
│   └── test_support_agent.py
├── data/
│   ├── support_memory.sqlite
│   └── mlflow.db
├── outputs/
│   └── evaluation_results.json
├── README.md
├── SELF_REVIEW.md
└── TEST_RESULTS.md
