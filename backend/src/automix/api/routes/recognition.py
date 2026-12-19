"""Song recognition (F05): POST /recognize with a short microphone recording."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from automix.api.deps import enforce_limit, get_services
from automix.api.routes.files import _read_capped
from automix.container import Services

router = APIRouter(tags=["recognition"])
MAX_CLIP_MB = 5


@router.post("/recognize")
@router.post("/v1/recognize", include_in_schema=False)
async def recognize(request: Request, file: UploadFile = File(...),
                    services: Services = Depends(get_services)) -> dict:
    """Identify a song from a 3-15 s clip. Returns {status: found|not_found, title, artist,
    album, release_date, cover, apple_music, spotify, timecode}."""
    enforce_limit(request, "recognize")
    data = await _read_capped(file, MAX_CLIP_MB * 1024 * 1024)
    return await run_in_threadpool(services.recognition.recognize, data, file.filename)
