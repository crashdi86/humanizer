"""A tiny in-process job runner.

Scanning 489 files, calibrating baselines against a local model, and running a
rewrite all take longer than a browser is willing to wait on one request. Each
becomes a job the UI polls, which also gives scans a live file-by-file progress
line instead of a spinner that might be hung.

State is deliberately in memory: jobs are meaningless across restarts, and the
durable results are already written to SQLite and the reports directory.
"""

from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

_LOCK = threading.Lock()
_JOBS: dict[str, "Job"] = {}
# One worker: the heavy steps all contend for the same model and the same SQLite
# file, so running them concurrently would add latency rather than remove it.
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="humanizer-job")

MAX_KEPT = 40


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"          # queued | running | done | error
    message: str = ""
    current: int = 0
    total: int = 0
    result: Any = None
    error: str = ""
    detail: str = ""
    _seq: int = field(default=0)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "message": self.message,
            "current": self.current,
            "total": self.total,
            "result": self.result,
            "error": self.error,
        }


def _prune() -> None:
    if len(_JOBS) <= MAX_KEPT:
        return
    finished = sorted(
        (j for j in _JOBS.values() if j.status in ("done", "error")), key=lambda j: j._seq
    )
    for job in finished[: len(_JOBS) - MAX_KEPT]:
        _JOBS.pop(job.id, None)


def submit(kind: str, fn: Callable[["Job"], Any]) -> Job:
    """Queue `fn`, which receives its own Job so it can report progress."""
    job = Job(id=uuid.uuid4().hex[:12], kind=kind, _seq=len(_JOBS))
    with _LOCK:
        _JOBS[job.id] = job
        _prune()

    def run() -> None:
        job.status = "running"
        try:
            job.result = fn(job)
            job.status = "done"
            job.message = job.message or "finished"
        except Exception as e:
            job.status = "error"
            job.error = str(e) or e.__class__.__name__
            job.detail = traceback.format_exc()

    _POOL.submit(run)
    return job


def get(job_id: str) -> Job | None:
    return _JOBS.get(job_id)


def progress(job: Job, current: int, total: int, message: str = "") -> None:
    job.current, job.total = current, total
    if message:
        job.message = message
