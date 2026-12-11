from pathlib import Path
from typing import TypedDict, Any
import json
import asyncio

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import chromadb

from langgraph.graph import StateGraph, START, END
from ragas import SingleTurnSample
from ragas.metrics import (
    _NonLLMContextRecall as NonLLMContextRecall,
    _NonLLMContextPrecisionWithReference as NonLLMContextPrecisionWithReference,
)

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT.parent / "W7D2-Haystack-Retrieval" / "data" / "pdfs"
DATASET_PATH = ROOT.parent / "W11D4-RAG-Evaluation" / "data" / "evaluation_dataset.json"
DB_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "w11d5_rag"


class LocalTfidfEmbeddings(Embeddings):
    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer(
            max_features=2048,
            token_pattern=r"(?u)\b\w+\b"
        )
        self.vectorizer.fit(texts)

    def embed_documents(self, texts):
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text):
        return self.vectorizer.transform([text]).toarray()[0].tolist()


class RAGState(TypedDict, total=False):
    question: str
    retrieved_contexts: list[str]
    retrieved_sources: list[str]
    reference_contexts: list[str]
    context_recall: float
    context_precision: float


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {DATASET_PATH}")
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def build_index():
    if not PDF_DIR.exists():
        raise FileNotFoundError(f"PDF source folder not found: {PDF_DIR}")

    documents = []
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        documents.extend(PyPDFLoader(str(pdf)).load())

    if not documents:
        raise RuntimeError(f"No PDF files were loaded from {PDF_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80
    )
    chunks = splitter.split_documents(documents)
    texts = [doc.page_content for doc in chunks]
    embeddings = LocalTfidfEmbeddings(texts)

    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )
    store.add_documents(chunks)

    return store, chunks


def select_reference_context(item, chunks):
    expected_source = Path(item["source"]).name
    candidates = [
        chunk for chunk in chunks
        if Path(chunk.metadata.get("source", "")).name == expected_source
        and chunk.page_content.strip()
    ]

    if not candidates:
        raise ValueError(
            f"No PDF chunks found for expected source: {expected_source}"
        )

    texts = [item["reference"]] + [chunk.page_content for chunk in candidates]
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        stop_words="english"
    )
    matrix = vectorizer.fit_transform(texts)
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    best_index = int(similarities.argmax())

    return candidates[best_index].page_content


def build_graph(store):
    recall_metric = NonLLMContextRecall()
    precision_metric = NonLLMContextPrecisionWithReference()

    def retrieve_node(state: RAGState):
        docs = store.similarity_search(state["question"], k=3)
        return {
            "retrieved_contexts": [doc.page_content for doc in docs],
            "retrieved_sources": sorted({
                Path(doc.metadata.get("source", "")).name
                for doc in docs
            })
        }

    def evaluate_node(state: RAGState):
        sample = SingleTurnSample(
            user_input=state["question"],
            retrieved_contexts=state["retrieved_contexts"],
            reference_contexts=state["reference_contexts"]
        )

        async def score_metrics():
            recall, precision = await asyncio.gather(
                recall_metric.single_turn_ascore(sample),
                precision_metric.single_turn_ascore(sample)
            )
            return float(recall), float(precision)

        recall, precision = asyncio.run(score_metrics())

        return {
            "context_recall": recall,
            "context_precision": precision
        }

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "evaluate")
    graph.add_edge("evaluate", END)

    return graph.compile()


def run_pipeline():
    import mlflow

    dataset = load_dataset()
    store, chunks = build_index()
    graph = build_graph(store)

    results = []
    for item in dataset:
        reference_context = select_reference_context(item, chunks)

        state = graph.invoke({
            "question": item["question"],
            "reference_contexts": [reference_context]
        })

        expected_source = Path(item["source"]).name
        source_hit = expected_source in state["retrieved_sources"]

        results.append({
            "id": item["id"],
            "question": item["question"],
            "expected_source": expected_source,
            "retrieved_sources": state["retrieved_sources"],
            "expected_source_retrieved": source_hit,
            "retrieved_context_count": len(state["retrieved_contexts"]),
            "reference_context": reference_context,
            "context_recall": state["context_recall"],
            "context_precision": state["context_precision"]
        })

    count = len(results)
    if count == 0:
        raise RuntimeError("No evaluation questions were processed.")

    mean_recall = sum(r["context_recall"] for r in results) / count
    mean_precision = sum(r["context_precision"] for r in results) / count
    source_recall = sum(
        int(r["expected_source_retrieved"]) for r in results
    ) / count

    mlflow.set_experiment("W11D5-Tracked-Evaluated-RAG")
    with mlflow.start_run(run_name="Local-LangGraph-Ragas-Evaluation"):
        mlflow.log_param("embedding_method", "Local TF-IDF")
        mlflow.log_param("vector_database", "ChromaDB")
        mlflow.log_param("orchestration", "LangGraph")
        mlflow.log_param("evaluation_framework", "Ragas 0.4.3")
        mlflow.log_param("retrieval_k", 3)
        mlflow.log_param("chunk_size", 500)
        mlflow.log_param("chunk_overlap", 80)
        mlflow.log_param("evaluation_questions", count)
        mlflow.log_param("pdf_chunks", len(chunks))

        mlflow.log_metric("mean_non_llm_context_recall", mean_recall)
        mlflow.log_metric("mean_non_llm_context_precision", mean_precision)
        mlflow.log_metric("expected_source_recall_at_3", source_recall)

        output_path = ROOT / "results" / "evaluation_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(results, indent=2),
            encoding="utf-8"
        )
        mlflow.log_artifact(str(output_path))

    summary = {
        "questions_evaluated": count,
        "pdf_chunks_indexed": len(chunks),
        "mean_non_llm_context_recall": mean_recall,
        "mean_non_llm_context_precision": mean_precision,
        "expected_source_recall_at_3": source_recall,
        "evaluation_type": "Ragas non-LLM context metrics"
    }

    summary_path = ROOT / "results" / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== W11D5 RAG EVALUATION =====")
    print(f"Questions evaluated: {count}")
    print(f"PDF chunks indexed: {len(chunks)}")
    print(f"Mean context recall: {mean_recall:.4f}")
    print(f"Mean context precision: {mean_precision:.4f}")
    print(f"Expected-source recall@3: {source_recall:.4f}")
    print("Results: results/evaluation_results.json")
    print("Summary: results/evaluation_summary.json")
    print("MLflow experiment: W11D5-Tracked-Evaluated-RAG")
    print("Evaluation uses Ragas non-LLM metrics; no LLM judge was used.")

    return summary


if __name__ == "__main__":
    run_pipeline()
