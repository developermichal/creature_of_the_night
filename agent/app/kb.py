"""Chroma-backed knowledge base: PDF ingestion, CPU embeddings, semantic search."""

import hashlib
import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings

from .chunking import chunk_pages
from .config import Settings
from .pdf import extract_pdf
from .schemas import BookInfo, Hit, IngestFileResult

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]


class NoTextError(ValueError):
    """The PDF has no extractable text layer (probably scanned)."""


def _fold(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


def _file_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


class KnowledgeBase:
    EMBED_BATCH = 64
    CATALOG_PAGE = 5000

    def __init__(self, settings: Settings):
        self.s = settings
        self._col = None
        self._embedder = None
        self._embed_lock = threading.Lock()
        self._catalog: list[BookInfo] | None = None
        self._catalog_lock = threading.Lock()

    # ------------------------------------------------------------ connection
    def connect(self, retries: int = 60, delay: float = 2.0) -> None:
        last: Exception | None = None
        for _ in range(retries):
            try:
                client = chromadb.HttpClient(
                    host=self.s.chroma_host,
                    port=self.s.chroma_port,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
                client.heartbeat()
                # embedding_function=None: we always pass our own vectors, never Chroma's default model.
                self._col = client.get_or_create_collection(self.s.chroma_collection, embedding_function=None)
                log.info("Connected to Chroma at %s:%s", self.s.chroma_host, self.s.chroma_port)
                return
            except Exception as exc:
                last = exc
                time.sleep(delay)
        raise RuntimeError(f"Chroma not reachable at {self.s.chroma_host}:{self.s.chroma_port}: {last}")

    @property
    def ready(self) -> bool:
        return self._col is not None

    def _require_ready(self) -> None:
        if self._col is None:
            raise RuntimeError("Knowledge base is not connected to Chroma")

    # ------------------------------------------------------------ embeddings (CPU)
    def _get_embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(model_name=self.s.embed_model, cache_dir=self.s.fastembed_cache)
        return self._embedder

    @staticmethod
    def _normalize(vectors) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        with self._embed_lock:
            vectors = list(self._get_embedder().passage_embed(texts))
        return self._normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        with self._embed_lock:
            vectors = list(self._get_embedder().query_embed([text]))
        return self._normalize(vectors)[0]

    def warmup(self) -> None:
        self.embed_query("warmup")

    # ------------------------------------------------------------ catalog
    def _invalidate(self) -> None:
        with self._catalog_lock:
            self._catalog = None

    def catalog(self) -> list[BookInfo]:
        with self._catalog_lock:
            if self._catalog is not None:
                return list(self._catalog)
        books = self._load_catalog()
        with self._catalog_lock:
            self._catalog = books
        return list(books)

    def _load_catalog(self) -> list[BookInfo]:
        self._require_ready()
        agg: dict[str, dict] = {}
        offset = 0
        while True:
            res = self._col.get(include=["metadatas"], limit=self.CATALOG_PAGE, offset=offset)
            metas = res.get("metadatas") or []
            if not metas:
                break
            for m in metas:
                a = agg.setdefault(
                    m["book_id"],
                    {"title": m["title"], "filename": m["filename"], "pages": 0, "chunks": 0},
                )
                a["chunks"] += 1
                a["pages"] = max(a["pages"], int(m.get("total_pages", m["page_end"])))
            offset += len(metas)
            if len(metas) < self.CATALOG_PAGE:
                break
        books = [BookInfo(book_id=book_id, **values) for book_id, values in agg.items()]
        return sorted(books, key=lambda b: b.title.casefold())

    def resolve_books(self, name: str) -> list[BookInfo]:
        """Map a (possibly approximate) book name from the LLM to indexed books."""
        needle = _fold(name)
        books = self.catalog()
        exact = [b for b in books if b.book_id == name or _fold(b.title) == needle]
        if exact:
            return exact
        return [b for b in books if needle and (needle in _fold(b.title) or needle in _fold(b.filename))]

    # ------------------------------------------------------------ ingest
    def ingest_pdf(self, path: Path, *, force: bool = False, on_progress: ProgressFn | None = None) -> IngestFileResult:
        self._require_ready()
        book_id = _file_id(path)

        existing = self._col.get(where={"book_id": book_id}, limit=1, include=["metadatas"])
        if existing["ids"]:
            if not force:
                info = next((b for b in self.catalog() if b.book_id == book_id), None)
                return IngestFileResult(
                    filename=path.name,
                    status="skipped",
                    book_id=book_id,
                    title=info.title if info else None,
                    chunks=info.chunks if info else 0,
                    detail="already indexed",
                )
            self._col.delete(where={"book_id": book_id})
            self._invalidate()

        meta_title, pages = extract_pdf(path)
        total_chars = sum(len(p) for p in pages)
        if not pages or total_chars < max(200, 30 * len(pages)):
            raise NoTextError("no extractable text (scanned PDF?). Run OCR first, e.g. with ocrmypdf.")

        title = meta_title or path.stem.replace("_", " ").strip()
        chunks = chunk_pages(pages, self.s.chunk_size, self.s.chunk_overlap)
        total = len(chunks)
        log.info("Indexing %r: %d pages, %d chunks", title, len(pages), total)

        try:
            for i in range(0, total, self.EMBED_BATCH):
                batch = chunks[i : i + self.EMBED_BATCH]
                vectors = self.embed_passages([c.text for c in batch])
                self._col.upsert(
                    ids=[f"{book_id}:{c.index:05d}" for c in batch],
                    embeddings=vectors.tolist(),
                    documents=[c.text for c in batch],
                    metadatas=[
                        {
                            "book_id": book_id,
                            "title": title,
                            "filename": path.name,
                            "page_start": c.page_start,
                            "page_end": c.page_end,
                            "chunk_index": c.index,
                            "total_pages": len(pages),
                        }
                        for c in batch
                    ],
                )
                if on_progress:
                    on_progress(min(i + len(batch), total), total)
        except Exception:
            self._col.delete(where={"book_id": book_id})  # no half-indexed books
            self._invalidate()
            raise

        self._invalidate()
        return IngestFileResult(filename=path.name, status="indexed", book_id=book_id, title=title, chunks=total)

    def delete_book(self, book_id: str) -> int:
        self._require_ready()
        info = next((b for b in self.catalog() if b.book_id == book_id), None)
        if info is None:
            return 0
        self._col.delete(where={"book_id": book_id})
        self._invalidate()
        return info.chunks

    # ------------------------------------------------------------ search
    def search(self, query: str, top_k: int = 6, book_ids: list[str] | None = None) -> list[Hit]:
        self._require_ready()
        if self._col.count() == 0:
            return []
        where = None
        if book_ids:
            where = {"book_id": book_ids[0]} if len(book_ids) == 1 else {"book_id": {"$in": book_ids}}

        vector = self.embed_query(query)
        res = self._col.query(
            query_embeddings=[vector.tolist()],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[Hit] = []
        for chunk_id, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            # Vectors are unit length and Chroma returns squared L2 distance: cosine = 1 - d / 2.
            score = 1.0 - float(dist) / 2.0
            if score < self.s.retrieval_min_score:
                continue
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    book_id=meta["book_id"],
                    title=meta["title"],
                    page_start=int(meta["page_start"]),
                    page_end=int(meta["page_end"]),
                    score=round(score, 3),
                    text=doc,
                )
            )
        return hits
