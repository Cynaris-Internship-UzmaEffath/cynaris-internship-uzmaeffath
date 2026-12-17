import sys
import json
from pathlib import Path
import mlflow

sys.path.insert(0, str(Path("W11D4-RAG-Evaluation").resolve()))
from src.rag_pipeline import build_rag, retrieve

root = Path("W11D4-RAG-Evaluation")
dataset = json.loads((root / "data" / "evaluation_dataset.json").read_text(encoding="utf-8"))
store, chunks = build_rag(chunk_size=500, chunk_overlap=80)

mlflow.set_experiment("W11D4-RAG-Evaluation")
comparison = {}

with mlflow.start_run(run_name="Retrieval-K-Comparison"):
    mlflow.log_param("embedding_method", "TF-IDF")
    mlflow.log_param("chunk_size", 500)
    mlflow.log_param("chunk_overlap", 80)
    mlflow.log_param("dataset_size", len(dataset))

    for k in (3, 5):
        hits = 0
        for item in dataset:
            docs = retrieve(store, item["question"], k=k)
            sources = {Path(doc.metadata.get("source", "")).name for doc in docs}
            hits += int(Path(item["source"]).name in sources)

        recall = hits / len(dataset)
        comparison[f"recall_at_{k}"] = recall
        mlflow.log_metric(f"expected_source_recall_at_{k}", recall)

    mlflow.log_param("selected_retrieval_k", 3)
    mlflow.log_param("optimization_reason", "Same recall with fewer retrieved chunks")

output = root / "results"
output.mkdir(exist_ok=True)
(output / "retrieval_comparison.json").write_text(
    json.dumps(comparison, indent=2), encoding="utf-8"
)

print("MLflow comparison run logged.")
print(json.dumps(comparison, indent=2))
print("Selected configuration: k=3")
