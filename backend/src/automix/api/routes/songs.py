"""Worldwide song search for the AI Cover Studio search bar, and preview import."""

from __future__ import annotations

from pathlib import PurePosixPath

import httpx
from fastapi import APIRouter, Depends, Header, Query, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from automix.api.deps import enforce_limit, get_services, rate_limit
from automix.api.routes.files import FileOut, UploadOut
from automix.container import Services
from automix.songs import SongResult

router = APIRouter(prefix="/v1/songs", tags=["songs"])


@router.get("/search", response_model=list[SongResult],
            dependencies=[Depends(rate_limit("search"))])
def search_songs(
    q: str = Query(min_length=2, max_length=100, examples=["Hum Tere Bin"]),
    limit: int = Query(default=10, ge=1, le=25),
    services: Services = Depends(get_services),
) -> list[SongResult]:
    assert services.songs is not None
    return services.songs.search(q, limit)


class PreviewIn(BaseModel):
    preview_url: str = Field(max_length=1000)
    title: str = Field(default="", max_length=200)
    artist: str = Field(default="", max_length=200)


@router.post("/preview", response_model=UploadOut, status_code=201)
async def import_preview(
    body: PreviewIn, request: Request,
    x_client_id: str | None = Header(default=None, max_length=64),
) -> UploadOut:
    """Save a search result's ~30 s preview to the library, to try a cover on a short clip
    before uploading the full song."""
    services: Services = get_services(request)
    assert services.songs is not None
    enforce_limit(request, "upload")
    data = await run_in_threadpool(services.songs.previews.fetch, body.preview_url)
    ext = PurePosixPath(httpx.URL(body.preview_url).path).suffix.lower()
    ext = ext if ext in {".m4a", ".mp3", ".aac", ".mp4"} else ".m4a"
    name = " - ".join(p for p in (body.artist.strip(), body.title.strip()) if p) or "song"
    settings = services.settings
    record, deduplicated = await run_in_threadpool(
        services.files.save_upload, data, filename=f"{name} (30s preview){ext}",
        client_id=x_client_id, max_duration_s=settings.max_upload_duration_s,
    )
    base = FileOut.of(record, settings.public_base_url.rstrip("/"))
    return UploadOut(**base.model_dump(), deduplicated=deduplicated,
                     message="Preview already in your library." if deduplicated
                     else "Preview added to your library.")
