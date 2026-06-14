import logging
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from documents.sample_docs import DOCUMENTS

logger = logging.getLogger(__name__)

# ── Embedding function (runs locally, no API key needed) ──────────────────────
_ef = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# ── ChromaDB in-memory client ─────────────────────────────────────────────────
_chroma_client = chromadb.Client()
_collection = None


def init_store() -> None:
    """
    Create the ChromaDB collection and insert all sample documents.
    Called once at application startup.
    """
    global _collection

    _collection = _chroma_client.get_or_create_collection(
        name="fxmedia_docs",
        embedding_function=_ef,
    )

    # Only insert if collection is empty (avoid duplicates on hot-reload)
    if _collection.count() == 0:
        _collection.add(
            documents=[doc["text"] for doc in DOCUMENTS],
            ids=[doc["id"] for doc in DOCUMENTS],
            metadatas=[doc["metadata"] for doc in DOCUMENTS],
        )
        logger.info("Vector store initialised with %d documents.", len(DOCUMENTS))
    else:
        logger.info(
            "Vector store already contains %d documents — skipping insert.",
            _collection.count(),
        )


def search_docs(query: str, n_results: int = 3) -> list[dict]:
    """
    Embed *query* and return the top-n_results most similar documents.

    Each item in the returned list has:
        text      – the document text
        score     – similarity score in [0, 1] (higher = more similar)
        metadata  – dict of metadata stored alongside the document
    """
    if _collection is None:
        raise RuntimeError("Vector store is not initialised. Call init_store() first.")

    raw = _collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    results = []
    for text, dist, meta in zip(
        raw["documents"][0],
        raw["distances"][0],
        raw["metadatas"][0],
    ):
        # ChromaDB returns L2 distances; convert to a 0-1 similarity score
        results.append({
            "text": text,
            "score": round(max(0.0, 1 - dist), 4),
            "metadata": meta,
        })

    return results
