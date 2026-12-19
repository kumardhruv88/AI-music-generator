"""Legacy synchronous routes the deployed frontend still calls.

They submit a normal job and block (in a worker thread) until it finishes, returning the
old response shape. New clients should use POST /v1/jobs and poll instead.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from automix.api.deps import enforce_limit, get_services
from automix.api.errors import STATUS_BY_CODE
from automix.container import Services
from automix.errors import AppError
from automix.models import JobStatus

router = APIRouter(tags=["compat"], include_in_schema=False)


class LegacyGenerateAI(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: str
    lyrics: str = ""
    duration: float = 30
    bpm: int | None = None
    seed: int | None = None
    inference_steps: int | None = Field(default=None, alias="steps")
    guidance_scale: float | None = Field(default=None, alias="cfg")


@router.post("/generate-ai")
def generate_ai(body: LegacyGenerateAI, request: Request,
                services: Services = Depends(get_services)) -> dict:
    enforce_limit(request, "generate")
    params = body.model_dump(exclude_none=True)
    job = services.jobs.submit("generate", params)
    job = services.jobs.wait(job.id, timeout_s=services.settings.compat_wait_seconds)
    if job.status == JobStatus.SUCCEEDED:
        return {**job.result, "job_id": job.id}
    if job.status == JobStatus.FAILED:
        error = job.error or {}
        code = error.get("code", "PROVIDER_ERROR")
        raise AppError(error.get("detail", "Generation failed."), code=code,
                       status_code=STATUS_BY_CODE.get(code, 502))
    raise AppError(
        f"Still generating. Poll GET /v1/jobs/{job.id} for the result.",
        code="TIMEOUT", status_code=504,
    )
