"""Liveness and readiness."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from automix import __version__
from automix.api.deps import get_services
from automix.container import Services

router = APIRouter(tags=["health"])


@router.get("/health")
def health(services: Services = Depends(get_services)) -> dict:
    """Cheap check for uptime monitors; also reports which capabilities are configured."""
    return {
        "status": "ok",
        "version": __version__,
        "capabilities": {
            "lyrics": services.gateway.configured,
            "music": services.router.configured,
            "prompt_guard": services.guard is not None,
            "analysis": services.analysis is not None,
            "tagging": bool(services.analysis and services.analysis.tagger is not None),
            "mix": services.mixer is not None,
            "voice_to_beat": services.voice_to_beat is not None,
            "style_transfer": services.style_transfer is not None,
            "remix": services.remix is not None,
            "recognition": bool(services.recognition and services.recognition.available),
            "full_song": bool(services.songs and services.songs.full_song is not None),
            "voice_studio": bool(services.separation and services.separation.available
                                 and services.converter is not None),
        },
    }
