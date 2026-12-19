"""AI observability: per provider/model latency (p50/p95), errors, cache hits, tokens."""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Depends, Header

from automix.api.deps import get_services
from automix.container import Services
from automix.errors import AppError

router = APIRouter(prefix="/v1/metrics", tags=["metrics"])


@router.get("/ai")
def ai_metrics(
    services: Services = Depends(get_services),
    authorization: str | None = Header(default=None),
) -> dict:
    token = services.settings.metrics_token
    if token is not None:
        expected = f"Bearer {token.get_secret_value()}"
        if not hmac.compare_digest((authorization or "").encode(), expected.encode()):
            raise AppError("Metrics token required.", code="UNAUTHORIZED", status_code=401)
    return {
        "providers": {
            "llm": services.gateway.provider_status(),
            "music": services.router.provider_status(),
        },
        "series": services.metrics.snapshot(),
    }
