import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path("W11D4-RAG-Evaluation").resolve()))
from src.rag_pipeline import build_rag, retrieve

root = Path("W11D4-RAG-Evaluation")
dataset = json.loads((root / "data" / "evaluation_dataset.json").read_text(encoding="utf-8"))
store, chunks = build_rag(chunk_size=500, chunk_overlap=80)

for k in (3, 5):
    hits = 0
    for item in dataset:
        docs = retrieve(store, item["question"], k=k)
        sources = {Path(doc.metadata.get("source", "")).name for doc in docs}
        hits += int(Path(item["source"]).name in sources)

    score = hits / len(dataset)
    print(f"Recall@{k}: {hits}/{len(dataset)} = {score:.4f}")

print(f"Questions: {len(dataset)} | Chunks: {len(chunks)}")
