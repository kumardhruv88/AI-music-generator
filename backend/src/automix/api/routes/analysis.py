"""Track analysis endpoints (F02)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from automix.api.deps import enforce_limit, get_services
from automix.container import Services

router = APIRouter(tags=["analysis"])


class AnalyzeIn(BaseModel):
    file_id: str = Field(min_length=1, max_length=32)


@router.post("/v1/analysis")
def analyze(body: AnalyzeIn, request: Request,
            services: Services = Depends(get_services)) -> dict:
    """BPM, beat grid, downbeats, key + Camelot, loudness and energy. Cached per audio."""
    enforce_limit(request, "analyze")
    return services.analysis.analyze(body.file_id)


@router.post("/analyze", include_in_schema=False)
def analyze_legacy(body: AnalyzeIn, request: Request,
                   services: Services = Depends(get_services)) -> dict:
    """Route the deployed frontend calls (api.analyzeFile); same response."""
    return analyze(body, request, services)
