"""Worldwide song search for the AI Cover Studio search bar."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from automix.api.deps import get_services, rate_limit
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
