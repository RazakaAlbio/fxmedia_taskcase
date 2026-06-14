import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import (
    AskRequest, AskResponse,
    SearchRequest, SearchResponse, SearchResult,
    RagRequest, RagResponse,
)

# ── Load environment variables ─────────────────────────────────────────────────
load_dotenv()

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan: initialise the vector store once at startup ─────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    from vector_store import init_store
    logger.info("Initialising vector store…")
    init_store()
    logger.info("Vector store ready.")
    yield  # application runs here
    logger.info("Shutting down.")


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FXMedia LLM Engineer Test",
    description=(
        "REST API covering Test Cases 1–3:\n"
        "- **POST /api/ask** — LLM API Wrapper\n"
        "- **POST /api/search** — Vector Database Similarity Search\n"
        "- **POST /api/rag** — Retrieval-Augmented Generation"
    ),
    version="1.0.0",
    lifespan=lifespan,
    redirect_slashes=False,   # prevent 307 → GET → 405 in Postman
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ───────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def health():
    return {"status": "ok", "message": "FXMedia LLM API is running."}


# ── Test Case 1: LLM API Wrapper ──────────────────────────────────────────────
@app.post("/api/ask", response_model=AskResponse, tags=["Test Case 1 – LLM Wrapper"])
async def ask(body: AskRequest):
    """
    Send a question to the LLM and receive a generated answer.

    - Responses are cached in memory (same question → same answer, no extra API call).
    - Each call is logged to `logs/llm_calls.jsonl`.
    """
    from llm_client import call_llm
    from openai import AuthenticationError, RateLimitError, APIError

    try:
        answer, cached = call_llm(body.question)
        return AskResponse(answer=answer, model="llama-3.1-8b-instant", cached=cached)

    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Invalid API key. Check your GROQ_API_KEY.")
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"LLM API error: {exc}")
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Test Case 2: Vector Database Search ───────────────────────────────────────
@app.post("/api/search", response_model=SearchResponse, tags=["Test Case 2 – Vector DB"])
async def search(body: SearchRequest):
    """
    Embed the query and return the top-3 most semantically similar documents
    from the local ChromaDB vector store.
    """
    from vector_store import search_docs

    try:
        raw_results = search_docs(body.query)
        results = [
            SearchResult(text=r["text"], score=r["score"], metadata=r["metadata"])
            for r in raw_results
        ]
        return SearchResponse(query=body.query, results=results)

    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error in /api/search")
        raise HTTPException(status_code=500, detail=str(exc))


# ── Test Case 3: RAG ──────────────────────────────────────────────────────────
@app.post("/api/rag", response_model=RagResponse, tags=["Test Case 3 – RAG"])
async def rag(body: RagRequest):
    """
    Full RAG pipeline:
    1. Retrieve the most relevant documents from the vector store.
    2. Build a context-augmented prompt.
    3. Send the prompt to the LLM.
    4. Return the query, the documents used as context, and the final answer.
    """
    from rag import rag_query
    from openai import AuthenticationError, RateLimitError, APIError

    try:
        result = rag_query(body.query)
        return RagResponse(**result)

    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Invalid API key. Check your GROQ_API_KEY.")
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"LLM API error: {exc}")
    except Exception as exc:
        logger.exception("Unexpected error in /api/rag")
        raise HTTPException(status_code=500, detail=str(exc))
