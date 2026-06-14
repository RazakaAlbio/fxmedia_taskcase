from pydantic import BaseModel
from typing import List, Optional


# ── Request Models ─────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str

class SearchRequest(BaseModel):
    query: str

class RagRequest(BaseModel):
    query: str


# ── Response Models ────────────────────────────────────────────────────────────

class AskResponse(BaseModel):
    answer: str
    model: str
    cached: bool = False

class SearchResult(BaseModel):
    text: str
    score: float
    metadata: Optional[dict] = None

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]

class RagResponse(BaseModel):
    query: str
    context_used: List[str]
    final_answer: str
