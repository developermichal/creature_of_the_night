import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import openai
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .config import get_settings
from .graph import build_graph
from .ingest_jobs import JobManager, list_pdfs
from .kb import KnowledgeBase
from .schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    Hit,
    IngestJob,
    KnowledgeBaseInfo,
    ToolTrace,
)

log = logging.getLogger("agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()

    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(settings.checkpoint_db)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    async with AsyncSqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:
        await checkpointer.setup()

        kb = KnowledgeBase(settings)
        await asyncio.to_thread(kb.connect)
        await asyncio.to_thread(kb.warmup)

        app.state.kb = kb
        app.state.jobs = JobManager(kb)
        app.state.checkpointer = checkpointer
        app.state.graph = build_graph(settings, kb, checkpointer)

        if settings.auto_ingest:
            pdfs = list_pdfs(settings.books_dir, settings.upload_dir)
            if pdfs:
                log.info("Auto-ingest: %d PDF(s) found", len(pdfs))
                app.state.jobs.submit(pdfs)

        yield


app = FastAPI(title="Coder RAG agent", version="1.0.0", lifespan=lifespan)


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


api = APIRouter(dependencies=[Depends(require_api_key)])


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else p.get("text", "") for p in content if isinstance(p, (str, dict)))
    return str(content)


# ------------------------------------------------------------------ health
@app.get("/health")
async def health(request: Request) -> dict:
    kb: KnowledgeBase = request.app.state.kb
    return {"status": "ok", "knowledge_base_connected": kb.ready}


# ------------------------------------------------------------------ chat
@api.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    thread_id = req.thread_id or uuid4().hex
    config = {
        "configurable": {"thread_id": thread_id, "use_kb": req.use_knowledge_base},
        "recursion_limit": 40,
    }
    try:
        result = await request.app.state.graph.ainvoke(
            {"messages": [HumanMessage(content=req.message)], "tool_rounds": 0},
            config=config,
        )
    except openai.APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="LLM service is not reachable") from exc
    except openai.APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"LLM service returned {exc.status_code}: {exc.message}") from exc

    messages = result["messages"]
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    turn = messages[last_human + 1 :]

    answer = next((_text(m.content) for m in reversed(turn) if isinstance(m, AIMessage) and not m.tool_calls), "")

    traces = [ToolTrace(name=c["name"], args=c["args"]) for m in turn if isinstance(m, AIMessage) for c in m.tool_calls]

    hits: dict[str, Hit] = {}
    for m in turn:
        if isinstance(m, ToolMessage) and m.name == "search_knowledge_base" and isinstance(m.artifact, list):
            for raw in m.artifact:
                hit = Hit.model_validate(raw)
                hits.setdefault(hit.chunk_id, hit)
    citations = [Citation.from_hit(h) for h in sorted(hits.values(), key=lambda h: h.score, reverse=True)]

    return ChatResponse(
        thread_id=thread_id,
        answer=answer,
        used_knowledge_base=any(t.name == "search_knowledge_base" for t in traces),
        citations=citations,
        tool_calls=traces,
    )


# ------------------------------------------------------------------ knowledge base
@api.get("/kb", response_model=KnowledgeBaseInfo)
async def kb_info(request: Request) -> KnowledgeBaseInfo:
    kb: KnowledgeBase = request.app.state.kb
    books = await asyncio.to_thread(kb.catalog)
    return KnowledgeBaseInfo(
        books=books,
        total_chunks=sum(b.chunks for b in books),
        embed_model=get_settings().embed_model,
        ingesting=request.app.state.jobs.busy,
    )


@api.post("/kb/scan", response_model=IngestJob, status_code=202)
async def kb_scan(request: Request, force: bool = False) -> IngestJob:
    """Index every PDF found in the mounted ./books folder and in the upload folder."""
    settings = get_settings()
    pdfs = list_pdfs(settings.books_dir, settings.upload_dir)
    return request.app.state.jobs.submit(pdfs, force=force)


@api.post("/kb/upload", response_model=IngestJob, status_code=202)
async def kb_upload(request: Request, files: list[UploadFile] = File(...), force: bool = False) -> IngestJob:
    """Upload one or more PDFs; they are indexed in the background."""
    settings = get_settings()
    limit = settings.max_upload_mb * 1024 * 1024
    upload_dir = Path(settings.upload_dir)
    saved: list[Path] = []

    for upload in files:
        name = Path(upload.filename or "book.pdf").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{name}: only .pdf files are accepted")
        dest = upload_dir / name
        size = 0
        with dest.open("wb") as out:
            while block := await upload.read(1 << 20):
                if size == 0 and not block.startswith(b"%PDF"):
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=400, detail=f"{name}: not a PDF file")
                size += len(block)
                if size > limit:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"{name}: larger than {settings.max_upload_mb} MB")
                out.write(block)
        saved.append(dest)

    return request.app.state.jobs.submit(saved, force=force)


@api.get("/kb/jobs/{job_id}", response_model=IngestJob)
async def kb_job(job_id: str, request: Request) -> IngestJob:
    job = request.app.state.jobs.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    return job


@api.get("/kb/search", response_model=list[Hit])
async def kb_search(q: str, request: Request, k: int = 6, book: str | None = None) -> list[Hit]:
    """Raw retrieval without the LLM. Handy for checking what the agent will see."""
    kb: KnowledgeBase = request.app.state.kb
    book_ids = None
    if book:
        matches = await asyncio.to_thread(kb.resolve_books, book)
        if not matches:
            raise HTTPException(status_code=404, detail=f"No indexed book matches {book!r}")
        book_ids = [b.book_id for b in matches]
    return await asyncio.to_thread(kb.search, q, max(1, min(k, 20)), book_ids)


@api.delete("/kb/{book_id}")
async def kb_delete(book_id: str, request: Request) -> dict:
    kb: KnowledgeBase = request.app.state.kb
    removed = await asyncio.to_thread(kb.delete_book, book_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Unknown book_id")
    return {"book_id": book_id, "chunks_removed": removed}


app.include_router(api)
