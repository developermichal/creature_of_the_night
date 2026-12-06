"""Background PDF ingestion. One job at a time; progress is visible through GET /kb/jobs/{id}."""

import asyncio
import logging
from pathlib import Path
from uuid import uuid4

from .kb import KnowledgeBase
from .schemas import IngestFileResult, IngestJob

log = logging.getLogger(__name__)

MAX_REMEMBERED_JOBS = 50


def list_pdfs(*directories: str) -> list[Path]:
    found: list[Path] = []
    for d in directories:
        root = Path(d)
        if root.is_dir():
            found.extend(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    return sorted(found)


class JobManager:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.jobs: dict[str, IngestJob] = {}
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()

    @property
    def busy(self) -> bool:
        return any(j.state != "done" for j in self.jobs.values())

    def submit(self, files: list[Path], force: bool = False) -> IngestJob:
        job = IngestJob(job_id=uuid4().hex[:12], files_total=len(files))
        self.jobs[job.job_id] = job
        while len(self.jobs) > MAX_REMEMBERED_JOBS:  # drop the oldest finished jobs
            oldest = next(iter(self.jobs))
            if self.jobs[oldest].state != "done":
                break
            del self.jobs[oldest]
        task = asyncio.create_task(self._run(job, files, force))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _run(self, job: IngestJob, files: list[Path], force: bool) -> None:
        async with self._lock:
            job.state = "running"

            def progress(done: int, total: int) -> None:
                job.chunks_done, job.chunks_total = done, total

            for path in files:
                job.current_file = path.name
                job.chunks_done = job.chunks_total = 0
                try:
                    result = await asyncio.to_thread(self.kb.ingest_pdf, path, force=force, on_progress=progress)
                except Exception as exc:
                    log.exception("Ingest failed for %s", path.name)
                    result = IngestFileResult(filename=path.name, status="failed", detail=str(exc))
                job.results.append(result)
            job.current_file = None
            job.state = "done"
