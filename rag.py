import logging
from vector_store import search_docs
from llm_client import call_llm

logger = logging.getLogger(__name__)


def rag_query(query: str, n_results: int = 3) -> dict:
    """
    Full RAG pipeline:
      1. Retrieve the top-n_results most relevant documents from the vector store.
      2. Build a context-augmented prompt.
      3. Send the prompt to the LLM.
      4. Return the query, retrieved context, and final answer.
    """

    # ── Step 1: Retrieve ───────────────────────────────────────────────────────
    search_results = search_docs(query, n_results=n_results)
    context_texts = [r["text"] for r in search_results]
    logger.info("RAG retrieved %d documents for query: %s...", len(context_texts), query[:60])

    # ── Step 2: Build prompt ───────────────────────────────────────────────────
    context_block = "\n".join([f"[{i+1}] {text}" for i, text in enumerate(context_texts)])

    prompt = f"""You are a knowledgeable assistant. Use ONLY the context below to answer the question.
If the context does not contain enough information, say so honestly.

Context:
{context_block}

Question:
{query}

Answer (based on the context above):"""

    # ── Step 3: Generate ───────────────────────────────────────────────────────
    answer, _ = call_llm(prompt)

    return {
        "query": query,
        "context_used": context_texts,
        "final_answer": answer,
    }
