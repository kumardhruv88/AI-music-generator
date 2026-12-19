"""Async job API: submit long-running generation, then poll."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, Field

from automix.api.deps import enforce_limit, get_services
from automix.container import Services
from automix.models import Job

router = APIRouter(prefix="/v1", tags=["jobs"])

# Job types that spend paid GPU time share the "generate" rate-limit bucket.
_GPU_JOBS = {"generate", "song", "cover", "voice_song", "mix", "voice_to_beat",
             "style_transfer", "remix"}


class JobSubmit(BaseModel):
    type: str = Field(min_length=1, max_length=40, examples=["generate"])
    params: dict[str, Any] = Field(default_factory=dict)


class JobAccepted(BaseModel):
    job_id: str
    status: str


class JobError(BaseModel):
    detail: str
    code: str


class JobOut(BaseModel):
    job_id: str
    type: str
    status: Literal["queued", "running", "succeeded", "failed"]
    progress: float
    stage: str | None
    result: dict[str, Any] | None
    error: JobError | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_job(cls, job: Job) -> JobOut:
        return cls(
            job_id=job.id, type=job.type, status=job.status, progress=job.progress or 0.0,
            stage=job.stage, result=job.result, error=job.error,
            created_at=job.created_at, updated_at=job.updated_at,
        )


@router.post("/jobs", status_code=202, response_model=JobAccepted)
def submit_job(
    body: JobSubmit,
    request: Request,
    services: Services = Depends(get_services),
    x_client_id: str | None = Header(default=None, max_length=64),
) -> JobAccepted:
    if body.type in _GPU_JOBS:
        enforce_limit(request, "generate")
    job = services.jobs.submit(body.type, body.params, client_id=x_client_id)
    return JobAccepted(job_id=job.id, status=job.status)


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, services: Services = Depends(get_services)) -> JobOut:
    return JobOut.from_job(services.jobs.get(job_id))
