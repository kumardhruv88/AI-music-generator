"""Ratings for voice renders: the signal the self-improving voice agent learns from (F12)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel, Field

from automix.api.deps import get_services
from automix.container import Services

router = APIRouter(prefix="/v1/renders", tags=["voices"])

ClientId = Header(default=None, max_length=64, alias="X-Client-Id")
Tag = Literal["great", "natural", "robotic", "muffled", "wrong-key", "off-timing",
              "not-my-voice", "artifacts"]


class FeedbackIn(BaseModel):
    rating: int = Field(ge=1, le=5)
    tags: list[Tag] = Field(default_factory=list, max_length=8)


class FeedbackOut(BaseModel):
    render_id: str
    rating: int
    tags: list[str]
    arm: str
    arm_score: float
    best_arm: str


@router.post("/{render_id}/feedback", response_model=FeedbackOut)
def rate_render(render_id: str, body: FeedbackIn, services: Services = Depends(get_services),
                client_id: str | None = ClientId) -> FeedbackOut:
    assert services.agent is not None
    tags = list(dict.fromkeys(body.tags))
    return FeedbackOut(**services.agent.feedback(render_id, client_id, body.rating, tags))
