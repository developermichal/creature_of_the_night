"""Pydantic models: the HTTP API contract and the internal records shared between modules."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- knowledge base
class BookInfo(BaseModel):
    book_id: str
    title: str
    filename: str
    pages: int
    chunks: int


class Hit(BaseModel):
    """One retrieved passage (internal; carries the full text)."""

    chunk_id: str
    book_id: str
    title: str
    page_start: int
    page_end: int
    score: float = Field(description="Cosine similarity, higher is better")
    text: str


class Citation(BaseModel):
    """A retrieved passage as exposed by the API (text shortened to an excerpt)."""

    book_id: str
    title: str
    page_start: int
    page_end: int
    score: float
    excerpt: str

    @classmethod
    def from_hit(cls, hit: Hit, max_chars: int = 300) -> "Citation":
        text = " ".join(hit.text.split())
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"
        return cls(
            book_id=hit.book_id,
            title=hit.title,
            page_start=hit.page_start,
            page_end=hit.page_end,
            score=hit.score,
            excerpt=text,
        )


class KnowledgeBaseInfo(BaseModel):
    books: list[BookInfo]
    total_chunks: int
    embed_model: str
    ingesting: bool


# ---------------------------------------------------------------- chat
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    thread_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_\-]{1,64}$",
        description="Reuse the returned thread_id to continue a conversation.",
    )
    use_knowledge_base: bool = Field(default=True, description="Set false to answer from the model alone.")


class ToolTrace(BaseModel):
    name: str
    args: dict[str, Any]


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    used_knowledge_base: bool
    citations: list[Citation] = Field(description="Passages retrieved from the books during this turn")
    tool_calls: list[ToolTrace]


# ---------------------------------------------------------------- ingestion jobs
class IngestFileResult(BaseModel):
    filename: str
    status: Literal["indexed", "skipped", "failed"]
    book_id: str | None = None
    title: str | None = None
    chunks: int = 0
    detail: str | None = None


class IngestJob(BaseModel):
    job_id: str
    state: Literal["queued", "running", "done"] = "queued"
    files_total: int = 0
    current_file: str | None = None
    chunks_done: int = 0
    chunks_total: int = 0
    results: list[IngestFileResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
