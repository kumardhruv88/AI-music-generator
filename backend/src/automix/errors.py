"""Domain errors. Every error the API returns has the shape {"detail": str, "code": str}."""

from __future__ import annotations


class AppError(Exception):
    status_code: int = 500
    code: str = "INTERNAL"

    def __init__(self, detail: str, *, code: str | None = None, status_code: int | None = None,
                 extra: dict | None = None):
        super().__init__(detail)
        self.detail = detail
        self.extra = extra or {}  # merged into the JSON error body (structured details)
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code


class InvalidParams(AppError):
    status_code = 400
    code = "INVALID_PARAMS"


class NotFound(AppError):
    status_code = 404
    code = "NOT_FOUND"


class ContentBlocked(AppError):
    status_code = 422
    code = "CONTENT_BLOCKED"


class RateLimited(AppError):
    status_code = 429
    code = "RATE_LIMITED"


class ProviderError(AppError):
    """An upstream AI provider (LLM, music model) failed or is not configured."""

    status_code = 502
    code = "PROVIDER_ERROR"
