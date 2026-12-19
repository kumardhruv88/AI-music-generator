"""Background jobs persisted in the database.

Long-running work (music generation takes 20-120 s) is submitted as a job, executed on a
thread pool, and polled by the client via GET /v1/jobs/{id}. Heavy compute happens on remote
GPU providers, so threads here mostly wait on network I/O.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from automix.db import Database
from automix.errors import AppError, InvalidParams, NotFound
from automix.models import Job, JobStatus, utcnow

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]


class JobContext:
    """Handed to job handlers so they can report progress without knowing about the DB."""

    _MIN_INTERVAL_S = 0.5

    def __init__(self, service: JobService, job_id: str, client_id: str | None = None):
        self._service = service
        self.job_id = job_id
        self.client_id = client_id  # who submitted the job (ownership checks in handlers)
        self._last_write = 0.0

    def progress(self, fraction: float, stage: str) -> None:
        now = time.monotonic()
        if now - self._last_write < self._MIN_INTERVAL_S and fraction < 1.0:
            return
        self._last_write = now
        self._service._update(self.job_id, progress=max(0.0, min(1.0, fraction)), stage=stage)


Handler = Callable[[BaseModel, JobContext], BaseModel]
Precheck = Callable[[BaseModel, str | None], None]  # raise AppError to reject at submit time


@dataclass(frozen=True)
class JobType:
    name: str
    params_model: type[BaseModel]
    handler: Handler
    precheck: Precheck | None = None


class JobService:
    def __init__(self, db: Database, workers: int = 2):
        self.db = db
        self._types: dict[str, JobType] = {}
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")
        self._lock = threading.Lock()

    # ── registry ────────────────────────────────────────────────────────────
    def register(self, name: str, params_model: type[BaseModel], handler: Handler,
                 precheck: Precheck | None = None) -> None:
        self._types[name] = JobType(name, params_model, handler, precheck)

    @property
    def types(self) -> list[str]:
        return sorted(self._types)

    # ── lifecycle ───────────────────────────────────────────────────────────
    def recover_interrupted(self) -> int:
        """Jobs left queued/running by a previous process can never finish: fail them."""
        with self.db.session() as s:
            stale = (
                s.query(Job).filter(Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING])).all()
            )
            for job in stale:
                job.status = JobStatus.FAILED
                job.stage = "failed"
                job.error = {"detail": "Server restarted while the job was running.",
                             "code": "INTERRUPTED"}
        return len(stale)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ── public API ──────────────────────────────────────────────────────────
    def submit(self, name: str, raw_params: dict[str, Any], client_id: str | None = None) -> Job:
        job_type = self._types.get(name)
        if job_type is None:
            raise InvalidParams(f"Unknown job type '{name}'. Available: {', '.join(self.types)}.")
        try:
            params = job_type.params_model.model_validate(raw_params)
        except ValidationError as exc:
            raise InvalidParams(format_validation_error(exc)) from exc
        if job_type.precheck is not None:
            job_type.precheck(params, client_id)

        job = Job(type=name, params=params.model_dump(mode="json"), client_id=client_id)
        with self.db.session() as s:
            s.add(job)
        self._pool.submit(self._run, job.id, job_type, params, client_id)
        return job

    def get(self, job_id: str) -> Job:
        with self.db.session() as s:
            job = s.get(Job, job_id)
        if job is None:
            raise NotFound(f"Job '{job_id}' not found.", code="JOB_NOT_FOUND")
        return job

    def wait(self, job_id: str, timeout_s: float, poll_s: float = 0.25) -> Job:
        """Blocking wait (used by tests and compatibility routes run in a thread)."""
        deadline = time.monotonic() + timeout_s
        while True:
            job = self.get(job_id)
            if job.status in JobStatus.TERMINAL or time.monotonic() >= deadline:
                return job
            time.sleep(poll_s)

    # ── internals ───────────────────────────────────────────────────────────
    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock, self.db.session() as s:
            job = s.get(Job, job_id)
            if job is None:
                return
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = utcnow()

    def _run(self, job_id: str, job_type: JobType, params: BaseModel,
             client_id: str | None = None) -> None:
        self._update(job_id, status=JobStatus.RUNNING, stage="starting", progress=0.0)
        ctx = JobContext(self, job_id, client_id)
        try:
            result = job_type.handler(params, ctx)
        except AppError as exc:
            log.warning("job failed: %s", exc.detail, extra={"job_id": job_id})
            self._update(job_id, status=JobStatus.FAILED, stage="failed",
                         error={"detail": exc.detail, "code": exc.code})
        except Exception:
            log.exception("job crashed", extra={"job_id": job_id})
            self._update(job_id, status=JobStatus.FAILED, stage="failed",
                         error={"detail": "Internal error while processing the job.",
                                "code": "INTERNAL"})
        else:
            self._update(job_id, status=JobStatus.SUCCEEDED, stage="done", progress=1.0,
                         result=result.model_dump(mode="json"))


def format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"] if p != "body")
        parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
    return "; ".join(parts)
