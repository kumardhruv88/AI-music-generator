"""Exception handlers: every error leaves the API as {"detail": str, "code": str}."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from automix.errors import AppError
from automix.jobs import format_validation_error

log = logging.getLogger(__name__)

# Job errors are stored as {detail, code}; map codes back to HTTP statuses for sync routes.
STATUS_BY_CODE = {
    "INVALID_PARAMS": 400,
    "INPUT_TOO_LONG": 400,
    "CONTENT_BLOCKED": 422,
    "PROMPT_INJECTION": 422,
    "ARTIST_IMPERSONATION": 422,
    "RATE_LIMITED": 429,
    "INTERRUPTED": 503,
    "PROVIDER_NOT_CONFIGURED": 503,
}


def error_response(status: int, detail: str, code: str, request: Request,
                   headers: dict[str, str] | None = None,
                   extra: dict | None = None) -> JSONResponse:
    body = {**(extra or {}), "detail": detail, "code": code}
    request_id = getattr(request.state, "request_id", None)
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(body, status_code=status, headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        headers = None
        retry_after = getattr(exc, "retry_after", None)
        if retry_after:
            headers = {"Retry-After": str(retry_after)}
        if exc.status_code >= 500:
            log.warning("%s: %s", exc.code, exc.detail,
                        extra={"request_id": getattr(request.state, "request_id", None)})
        return error_response(exc.status_code, exc.detail, exc.code, request, headers,
                              getattr(exc, "extra", None))

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(400, format_validation_error(exc), "INVALID_PARAMS", request)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_response(exc.status_code, str(exc.detail), f"HTTP_{exc.status_code}",
                              request, getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error",
                      extra={"request_id": getattr(request.state, "request_id", None)})
        return error_response(500, "Internal server error.", "INTERNAL", request)
