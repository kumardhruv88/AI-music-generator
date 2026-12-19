"""Prompt-to-lyrics (synchronous: LLM answers in a few seconds)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from automix.api.deps import get_services, rate_limit
from automix.container import Services
from automix.errors import InvalidParams
from automix.lyrics.schemas import LyricsRequest, LyricsResponse

router = APIRouter(prefix="/v1", tags=["lyrics"])


# A plain `def` route: FastAPI runs it in a worker thread, so the blocking LLM call
# never stalls the event loop.
@router.post("/lyrics", response_model=LyricsResponse,
             dependencies=[Depends(rate_limit("lyrics"))])
def write_lyrics(body: LyricsRequest, services: Services = Depends(get_services)) -> LyricsResponse:
    if not (body.prompt or body.subject):
        raise InvalidParams("Describe the song in 'prompt' or 'subject'.")
    return services.lyrics.generate(body)
