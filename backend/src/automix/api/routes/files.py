"""Audio downloads."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from automix.api.deps import get_services
from automix.container import Services

router = APIRouter(tags=["files"])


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
