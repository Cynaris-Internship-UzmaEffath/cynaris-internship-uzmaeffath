import json
from pathlib import Path
import mlflow
from src.rag_pipeline import build_rag, retrieve

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "evaluation_dataset.json"

def main():
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    store, chunks = build_rag(chunk_size=500, chunk_overlap=80)

    mlflow.set_experiment("W11D4-RAG-Evaluation")
    with mlflow.start_run(run_name="TFIDF-Chroma-Baseline"):
        mlflow.log_param("embedding_method", "TF-IDF (local)")
        mlflow.log_param("vector_database", "ChromaDB")
        mlflow.log_param("chunk_size", 500)
        mlflow.log_param("chunk_overlap", 80)
        mlflow.log_param("retrieval_k", 3)
        mlflow.log_param("dataset_questions", len(dataset))
        mlflow.log_param("chunk_count", len(chunks))

        rows = []
        source_hits = 0
        for item in dataset:
            docs = retrieve(store, item["question"], k=3)
            sources = sorted({
                Path(doc.metadata.get("source", "")).name
                for doc in docs
            })
            hit = Path(item["source"]).name in sources
            source_hits += int(hit)
            rows.append({
                "id": item["id"],
                "question": item["question"],
                "expected_source": item["source"],
                "retrieved_sources": sources,
                "expected_source_retrieved": hit,
                "retrieved_contexts": [doc.page_content for doc in docs],
                "reference": item["reference"]
            })

        source_recall = source_hits / len(dataset) if dataset else 0
        mlflow.log_metric("expected_source_recall_at_3", source_recall)
        mlflow.log_metric("evaluated_questions", len(rows))

        output = ROOT / "results"
        output.mkdir(exist_ok=True)
        (output / "retrieval_results.json").write_text(
            json.dumps(rows, indent=2),
            encoding="utf-8"
        )

        print(f"Questions evaluated: {len(rows)}")
        print(f"PDF chunks indexed: {len(chunks)}")
        print(f"Expected-source retrieval recall@3: {source_recall:.4f}")
        print("Results saved to results/retrieval_results.json")
        print("MLflow run logged under W11D4-RAG-Evaluation")
        print("Note: This is a retrieval diagnostic, not a Ragas LLM-judge score.")

if __name__ == "__main__":
    main()
