"""ASGI entry point.

Run locally:  uvicorn automix.main:app --reload --app-dir src
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from automix import __version__
from automix.api.errors import install_error_handlers
from automix.api.middleware import RequestIdMiddleware
from automix.api.ratelimit import RateLimiter
from automix.api.routes import (
    analysis,
    compat,
    files,
    health,
    jobs,
    lyrics,
    metrics,
    recognition,
    renders,
    songs,
    voices,
)
from automix.container import Services, build_services
from automix.logging_setup import configure_logging
from automix.settings import Settings, get_settings


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or (services.settings if services else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services or build_services(settings)
        svc.start()
        app.state.services = svc
        try:
            yield
        finally:
            svc.close()

    if settings.env != "test":
        configure_logging(settings.log_level)

    app = FastAPI(
        title="AutoMixAI API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.env != "production" else None,
        redoc_url=None,
    )
    app.state.limiter = RateLimiter()

    # Order matters: the last middleware added runs first, so CORS headers are added
    # even to error responses produced inside the request-id middleware.
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Retry-After"],
        max_age=600,
    )
    install_error_handlers(app)

    for module in (health, lyrics, jobs, files, voices, renders, songs, analysis,
                   recognition, compat, metrics):
        app.include_router(module.router)
    return app


app = create_app()
