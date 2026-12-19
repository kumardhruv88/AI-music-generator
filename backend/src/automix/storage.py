"""File storage. LocalStorage keeps files on disk; an S3/R2 backend can implement the same API."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path, PurePath
from typing import Protocol

from automix.audio.io import UnsupportedAudio, probe, transcode_to_flac
from automix.db import Database
from automix.errors import AppError, NotFound
from automix.models import StoredFile, new_id

log = logging.getLogger(__name__)

AUDIO_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "m4a": "audio/mp4",
    "webm": "audio/webm",
    "mid": "audio/midi",
}
_SAFE_EXT = re.compile(r"^[a-z0-9]{2,5}$")


class BlobStore(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def path(self, key: str) -> Path: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...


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

    def delete(self, key: str) -> None:
        self._resolve(key).unlink(missing_ok=True)


def clean_filename(name: str | None, limit: int = 120) -> str:
    """Display name only (storage keys are ids): drop paths and control chars, cap length."""
    base = PurePath((name or "").replace("\\", "/")).name
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip() or "audio"
    stem, dot, ext = base.rpartition(".")
    if not dot:
        return base[:limit]
    return f"{stem[: max(1, limit - len(ext) - 1)]}.{ext[:8]}"


class FileService:
    def __init__(self, db: Database, blobs: BlobStore):
        self.db = db
        self.blobs = blobs

    def save_audio(
        self, data: bytes, *, ext: str, kind: str, filename: str | None = None,
        client_id: str | None = None,
    ) -> StoredFile:
        ext = ext.lower().lstrip(".")
        if not _SAFE_EXT.match(ext):
            raise ValueError(f"Unsafe file extension: {ext!r}")
        file_id = new_id()
        key = f"{kind}s/{file_id}.{ext}"
        self.blobs.put(key, data)
        info = probe(data)
        record = StoredFile(
            id=file_id,
            kind=kind,
            storage_key=key,
            filename=filename or f"{file_id}.{ext}",
            mime=AUDIO_MIME.get(ext, "application/octet-stream"),
            size_bytes=len(data),
            duration_s=round(info.duration, 3) if info else None,
            sample_rate=info.sr if info else None,
            channels=info.channels if info else None,
            sha256=hashlib.sha256(data).hexdigest(),
            client_id=client_id,
        )
        with self.db.session() as s:
            s.add(record)
        return record

    def save_upload(
        self, data: bytes, *, filename: str, client_id: str | None, max_duration_s: float,
        kind: str = "upload",
    ) -> tuple[StoredFile, bool]:
        """Validate and store a user upload. Returns (record, deduplicated).

        Only the header is probed, never the whole file decoded. Formats libsndfile can't read
        are converted to FLAC once here, so every later step can read just a section.
        """
        digest = hashlib.sha256(data).hexdigest()
        existing = self._find(digest, client_id, kind)
        if existing is not None:
            return existing, True

        name = clean_filename(filename)
        info = probe(data)
        if info is None:
            converted = transcode_to_flac(data)
            info = probe(converted) if converted else None
            if info is None:
                raise UnsupportedAudio(
                    "Could not read this audio file. Use WAV, MP3, FLAC, OGG or M4A.")
            data, name = converted, f"{PurePath(name).stem}.flac"
        if info.duration > max_duration_s:
            raise AppError(
                f"The track is {info.duration / 60:.1f} min long; the limit is "
                f"{max_duration_s / 60:.0f} min.", code="TOO_LONG", status_code=422)
        record = self.save_audio(data, ext=info.ext, kind=kind, filename=name,
                                 client_id=client_id)
        # Dedupe on the bytes the user sent, even when we stored a transcoded copy.
        if record.sha256 != digest:
            with self.db.session() as s:
                s.get(StoredFile, record.id).sha256 = digest
            record.sha256 = digest
        return record, False

    def _find(self, sha256: str, client_id: str | None, kind: str) -> StoredFile | None:
        with self.db.session() as s:
            record = (
                s.query(StoredFile)
                .filter_by(sha256=sha256, client_id=client_id, kind=kind)
                .first()
            )
        if record is not None and self.blobs.exists(record.storage_key):
            return record
        return None

    def list(self, *, client_id: str | None, kind: str = "upload",
             limit: int = 100) -> list[StoredFile]:
        with self.db.session() as s:
            return (
                s.query(StoredFile)
                .filter_by(client_id=client_id, kind=kind)
                .order_by(StoredFile.created_at.desc())
                .limit(limit)
                .all()
            )

    def delete(self, file_id: str) -> None:
        """Remove the record and its blob (used for privacy deletes and rejected takes)."""
        with self.db.session() as s:
            record = s.get(StoredFile, file_id)
            if record is None:
                return
            key = record.storage_key
            s.delete(record)
        self.blobs.delete(key)

    def read_bytes(self, record: StoredFile) -> bytes:
        return self.blobs.path(record.storage_key).read_bytes()

    def get(self, file_id: str) -> StoredFile:
        with self.db.session() as s:
            record = s.get(StoredFile, file_id)
        if record is None or not self.blobs.exists(record.storage_key):
            raise NotFound(f"File '{file_id}' not found.", code="FILE_NOT_FOUND")
        return record

    def local_path(self, record: StoredFile) -> Path:
        return self.blobs.path(record.storage_key)
