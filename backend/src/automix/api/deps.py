"""FastAPI dependencies shared by the routers."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Request

from automix.api.ratelimit import RateLimiter, client_ip
from automix.container import Services


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_limiter(request: Request) -> RateLimiter:
    return request.app.state.limiter


def enforce_limit(request: Request, bucket: str) -> None:
    services = get_services(request)
    settings = services.settings
    limits = {
        "lyrics": settings.rate_limit_lyrics_per_hour,
        "generate": settings.rate_limit_generate_per_hour,
        "upload": settings.rate_limit_upload_per_hour,
        "search": settings.rate_limit_search_per_hour,
        "analyze": settings.rate_limit_analyze_per_hour,
        "recognize": settings.rate_limit_recognize_per_hour,
    }
    ip = client_ip(request, settings.trusted_proxy_hops)
    get_limiter(request).hit(bucket, ip, limits[bucket])


def rate_limit(bucket: str) -> Callable[[Request], None]:
    def dependency(request: Request) -> None:
        enforce_limit(request, bucket)

    return dependency
