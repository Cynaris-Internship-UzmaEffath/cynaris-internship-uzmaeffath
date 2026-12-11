from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT.parent / "W7D2-Haystack-Retrieval" / "data" / "pdfs"
DB_DIR = ROOT / "chroma_db"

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

def build_rag(chunk_size=500, chunk_overlap=80):
    if not PDF_DIR.exists():
        raise FileNotFoundError(f"PDF source folder not found: {PDF_DIR}")

    documents = []
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        documents.extend(PyPDFLoader(str(pdf)).load())

    if not documents:
        raise RuntimeError("No PDF documents were loaded.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    texts = [doc.page_content for doc in chunks]
    embeddings = LocalTfidfEmbeddings(texts)

    store = Chroma(
        collection_name="w11d4_rag",
        persist_directory=str(DB_DIR),
        embedding_function=embeddings
    )
    store.add_documents(chunks)
    return store, chunks

def retrieve(store, question, k=3):
    results = store.similarity_search(question, k=k)
    return results
