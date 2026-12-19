"""File storage. LocalStorage keeps files on disk; an S3/R2 backend can implement the same API."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Protocol

import soundfile as sf

from automix.db import Database
from automix.errors import NotFound
from automix.models import StoredFile, new_id

log = logging.getLogger(__name__)

AUDIO_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "m4a": "audio/mp4",
    "webm": "audio/webm",
}
_SAFE_EXT = re.compile(r"^[a-z0-9]{2,5}$")


class BlobStore(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def path(self, key: str) -> Path: ...
    def exists(self, key: str) -> bool: ...


class LocalBlobStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError(f"Storage key escapes the storage root: {key!r}")
        return path

    def put(self, key: str, data: bytes) -> None:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)

    def path(self, key: str) -> Path:
        return self._resolve(key)

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()


def probe_duration(data: bytes) -> float | None:
    """Best-effort duration in seconds; None if libsndfile can't read the format."""
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        return None
    return round(float(info.frames) / float(info.samplerate), 3) if info.samplerate else None


class FileService:
    def __init__(self, db: Database, blobs: BlobStore):
        self.db = db
        self.blobs = blobs

    def save_audio(
        self, data: bytes, *, ext: str, kind: str, filename: str | None = None
    ) -> StoredFile:
        ext = ext.lower().lstrip(".")
        if not _SAFE_EXT.match(ext):
            raise ValueError(f"Unsafe file extension: {ext!r}")
        file_id = new_id()
        key = f"{kind}s/{file_id}.{ext}"
        self.blobs.put(key, data)
        record = StoredFile(
            id=file_id,
            kind=kind,
            storage_key=key,
            filename=filename or f"{file_id}.{ext}",
            mime=AUDIO_MIME.get(ext, "application/octet-stream"),
            size_bytes=len(data),
            duration_s=probe_duration(data),
        )
        with self.db.session() as s:
            s.add(record)
        return record

    def get(self, file_id: str) -> StoredFile:
        with self.db.session() as s:
            record = s.get(StoredFile, file_id)
        if record is None or not self.blobs.exists(record.storage_key):
            raise NotFound(f"File '{file_id}' not found.", code="FILE_NOT_FOUND")
        return record

    def local_path(self, record: StoredFile) -> Path:
        return self.blobs.path(record.storage_key)
