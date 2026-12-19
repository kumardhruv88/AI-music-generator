"""Audio uploads, library listing, metadata and downloads (F01)."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, File, Header, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from automix.api.deps import enforce_limit, get_services
from automix.container import Services
from automix.errors import AppError
from automix.models import StoredFile

router = APIRouter(tags=["files"])

_CHUNK = 1 << 20


class FileOut(BaseModel):
    file_id: str
    filename: str
    kind: str
    duration: float | None
    sample_rate: int | None
    channels: int | None
    size_bytes: int
    mime: str
    url: str
    created_at: datetime

    @classmethod
    def of(cls, record: StoredFile, base_url: str) -> FileOut:
        return cls(
            file_id=record.id, filename=record.filename, kind=record.kind,
            duration=record.duration_s, sample_rate=record.sample_rate,
            channels=record.channels, size_bytes=record.size_bytes, mime=record.mime,
            url=f"{base_url}/v1/files/{record.id}/download", created_at=record.created_at,
        )


class UploadOut(FileOut):
    deduplicated: bool
    message: str


async def _read_capped(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream the upload and stop as soon as it exceeds the limit (never buffer a huge file)."""
    chunks, total = [], 0
    while chunk := await upload.read(_CHUNK):
        total += len(chunk)
        if total > max_bytes:
            raise AppError(f"File is larger than {max_bytes // (1 << 20)} MB.",
                           code="TOO_LARGE", status_code=413)
        chunks.append(chunk)
    return b"".join(chunks)


async def _upload(request: Request, file: UploadFile, client_id: str | None) -> UploadOut:
    services: Services = get_services(request)
    settings = services.settings
    enforce_limit(request, "upload")
    data = await _read_capped(file, settings.max_upload_mb << 20)
    record, deduplicated = await run_in_threadpool(
        services.files.save_upload, data, filename=file.filename or "audio",
        client_id=client_id, max_duration_s=settings.max_upload_duration_s,
    )
    base = FileOut.of(record, settings.public_base_url.rstrip("/"))
    return UploadOut(
        **base.model_dump(), deduplicated=deduplicated,
        message="File already uploaded." if deduplicated else "File uploaded successfully.",
    )


@router.post("/v1/files", response_model=UploadOut, status_code=201)
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    x_client_id: str | None = Header(default=None, max_length=64),
) -> UploadOut:
    return await _upload(request, file, x_client_id)


@router.post("/upload", response_model=UploadOut, include_in_schema=False)
async def legacy_upload(
    request: Request,
    file: UploadFile = File(...),
    x_client_id: str | None = Header(default=None, max_length=64),
) -> UploadOut:
    """Legacy path used by the current UploadPage (same response, 200 instead of 201)."""
    return await _upload(request, file, x_client_id)


@router.get("/v1/files", response_model=list[FileOut])
def list_files(
    services: Services = Depends(get_services),
    x_client_id: str | None = Header(default=None, max_length=64),
    kind: str = "upload",
) -> list[FileOut]:
    base = services.settings.public_base_url.rstrip("/")
    return [FileOut.of(r, base) for r in services.files.list(client_id=x_client_id, kind=kind)]


@router.get("/v1/files/{file_id}", response_model=FileOut)
def file_info(file_id: str, services: Services = Depends(get_services)) -> FileOut:
    return FileOut.of(services.files.get(file_id), services.settings.public_base_url.rstrip("/"))


def _serve(file_id: str, services: Services) -> FileResponse:
    record = services.files.get(file_id)
    return FileResponse(
        services.files.local_path(record),
        media_type=record.mime,
        filename=record.filename,
        headers={"Cache-Control": "public, max-age=86400, immutable"},
    )


@router.get("/v1/files/{file_id}/download")
def download(file_id: str, services: Services = Depends(get_services)) -> FileResponse:
    return _serve(file_id, services)


@router.get("/output/{file_id}", include_in_schema=False)
def legacy_output(file_id: str, services: Services = Depends(get_services)) -> FileResponse:
    """Legacy path used by the current frontend (api.getOutputUrl)."""
    return _serve(file_id, services)
