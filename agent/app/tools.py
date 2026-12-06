"""LangChain tools the agent can call. They close over the KnowledgeBase instance."""

import asyncio

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from .config import Settings
from .kb import KnowledgeBase
from .schemas import Hit


class SearchArgs(BaseModel):
    query: str = Field(description="Specific search query: concepts, API names or key terms (not the whole user message).")
    book: str | None = Field(
        default=None,
        description="Optional. Restrict the search to one book: its title, or a distinctive part of it, as listed in your knowledge base.",
    )
    top_k: int = Field(default=6, ge=1, le=12, description="How many passages to return.")


def _format_hits(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        pages = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}-{h.page_end}"
        blocks.append(f'[{i}] "{h.title}", {pages} (relevance {h.score:.2f})\n{h.text}')
    return "\n\n---\n\n".join(blocks)


def build_tools(kb: KnowledgeBase, settings: Settings) -> list[BaseTool]:
    @tool("search_knowledge_base", args_schema=SearchArgs, response_format="content_and_artifact")
    async def search_knowledge_base(query: str, book: str | None = None, top_k: int = settings.retrieval_top_k):
        """Semantic search over the private library of technical books (PDF).
        Returns the most relevant passages with book title and page numbers.
        Use it when the question likely relates to these books, or when you lack reliable knowledge yourself."""
        book_ids = None
        if book:
            matches = await asyncio.to_thread(kb.resolve_books, book)
            if not matches:
                titles = ", ".join(f'"{b.title}"' for b in await asyncio.to_thread(kb.catalog)) or "none"
                return f'No indexed book matches "{book}". Indexed books: {titles}.', []
            book_ids = [b.book_id for b in matches]

        hits = await asyncio.to_thread(kb.search, query, top_k, book_ids)
        if not hits:
            return "No relevant passages found. Try different wording, or answer from general knowledge and say so.", []
        return _format_hits(hits), [h.model_dump() for h in hits]

    @tool("list_books")
    async def list_books() -> str:
        """List every book currently indexed in the knowledge base, with page counts."""
        books = await asyncio.to_thread(kb.catalog)
        if not books:
            return "The knowledge base is empty."
        return "\n".join(f'- "{b.title}" ({b.pages} pages, file: {b.filename})' for b in books)

    return [search_knowledge_base, list_books]
