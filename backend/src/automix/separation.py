"""Source separation: split a song into vocals / drums / bass / other.

- HFSpaceSeparator    vocals / instrumental on a free ZeroGPU Space (the instrumental is stored
                      as the "other" stem; drums and bass stay empty)
- FalDemucsSeparator  Demucs (htdemucs) on fal.ai's queue API, pay per second of audio
- MockSeparator       deterministic FFT band split for local development and tests
- SeparationService   cuts the section, calls a separator, stores stems, caches by content

Instrumental = drums + bass + other, so covers keep the original beat and music.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import numpy as np
from sqlalchemy import select

from automix.ai.providers import RetryableProviderError
from automix.audio.io import Audio, decode, encode, from_array, match_length, read_section
from automix.db import Database
from automix.errors import AppError, ProviderError
from automix.models import StemSet
from automix.remote import data_uri, download_audio, raise_for_status, wait_or_timeout
from automix.storage import FileService

ProgressFn = Callable[[float, str], None]
STEMS = ("vocals", "drums", "bass", "other")
ACCOMPANIMENT = ("drums", "bass", "other")


@dataclass
class SeparationResult:
    stems: dict[str, tuple[bytes, str]]  # name -> (audio bytes, extension)
    provider: str
    model: str


class Separator(Protocol):
    name: str
    model: str

    def separate(self, audio: bytes, ext: str, progress: ProgressFn) -> SeparationResult: ...


def _noop(_p: float, _s: str) -> None:
    return None


@dataclass
class FalDemucsSeparator:
    api_key: str
    model_id: str = "fal-ai/demucs"
    demucs_model: str = "htdemucs"
    output_format: str = "mp3"
    timeout_s: float = 600.0
    poll_s: float = 2.0
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    name: str = "fal"

    @property
    def model(self) -> str:
        return self.demucs_model

    def _payload(self, audio: bytes, ext: str) -> dict[str, Any]:
        return {"audio_url": data_uri(audio, ext), "model": self.demucs_model,
                "stems": list(STEMS), "output_format": self.output_format}

    def separate(self, audio: bytes, ext: str, progress: ProgressFn = _noop) -> SeparationResult:
        headers = {"Authorization": f"Key {self.api_key}", "Content-Type": "application/json"}
        deadline = time.monotonic() + self.timeout_s
        with httpx.Client(timeout=120, transport=self.transport, headers=headers) as client:
            try:
                submit = client.post(f"https://queue.fal.run/{self.model_id}",
                                     json=self._payload(audio, ext))
                raise_for_status(self.name, submit)
                ticket = submit.json()
                status_url, response_url = ticket["status_url"], ticket["response_url"]
                progress(0.1, "queued")
                while True:
                    status = client.get(status_url)
                    raise_for_status(self.name, status)
                    state = status.json().get("status")
                    if state == "COMPLETED":
                        break
                    progress(0.2 if state == "IN_QUEUE" else 0.45,
                             "queued" if state == "IN_QUEUE" else "separating")
                    wait_or_timeout(deadline, self.poll_s, self.sleep, "stem separation")
                result = client.get(response_url)
                raise_for_status(self.name, result)
                body = result.json()
                missing = [s for s in STEMS if not (body.get(s) or {}).get("url")]
                if missing:
                    raise ProviderError(f"{self.name}: response is missing {', '.join(missing)}.")
                stems = {}
                for i, stem in enumerate(STEMS):
                    progress(0.6 + 0.1 * i, f"downloading {stem}")
                    stems[stem] = download_audio(client, self.name, body[stem]["url"])
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (KeyError, ValueError, TypeError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc
        return SeparationResult(stems=stems, provider=self.name, model=self.demucs_model)


@dataclass
class HFSpaceSeparator:
    token: str | None
    space: str = "r3gm/Audio_separator"
    transport: httpx.BaseTransport | None = None
    name: str = "hfspace"

    @property
    def model(self) -> str:
        return f"space:{self.space}"

    def separate(self, audio: bytes, ext: str, progress: ProgressFn = _noop) -> SeparationResult:
        from automix.restyle.spaces import SpaceVocalSplitter  # avoid an import cycle

        progress(0.1, "separating vocals on the free GPU")
        splitter = SpaceVocalSplitter(self.token, self.space, transport=self.transport)
        vocals, instrumental = splitter.split(audio, ext)
        progress(0.9, "separated")
        return SeparationResult(stems={"vocals": vocals, "other": instrumental},
                                provider=self.name, model=self.model)


@dataclass
class MockSeparator:
    """Splits by frequency band so stems sum back to the input exactly. Not real separation,
    but deterministic and shaped like the real thing for tests and offline development."""

    name: str = "mock"
    model: str = "mock-bands"
    bands: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "bass": (0.0, 180.0), "vocals": (180.0, 3500.0),
        "drums": (3500.0, 9000.0), "other": (9000.0, float("inf"))})

    def separate(self, audio: bytes, ext: str, progress: ProgressFn = _noop) -> SeparationResult:
        clip = decode(audio, ext)
        spectrum = np.fft.rfft(clip.samples, axis=0)
        freqs = np.fft.rfftfreq(clip.frames, 1.0 / clip.sr)
        stems = {}
        for stem in STEMS:
            lo, hi = self.bands[stem]
            mask = ((freqs >= lo) & (freqs < hi))[:, None]
            part = np.fft.irfft(spectrum * mask, n=clip.frames, axis=0)
            stems[stem] = (encode(from_array(part, clip.sr), "wav"), "wav")
        progress(0.9, "separated")
        return SeparationResult(stems=stems, provider=self.name, model=self.model)


def stem_cache_key(source_sha256: str, start_s: float, end_s: float | None, model: str) -> str:
    end = "end" if end_s is None else f"{end_s:.3f}"
    raw = f"{source_sha256}|{start_s:.3f}|{end}|{model}"
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Stems:
    stem_set_id: str
    files: dict[str, str]  # stem -> file id
    cached: bool
    provider: str
    model: str


class SeparationService:
    def __init__(self, db: Database, files: FileService, separator: Separator | None):
        self.db = db
        self.files = files
        self.separator = separator

    @property
    def available(self) -> bool:
        return self.separator is not None

    def separate(self, file_id: str, *, start_s: float = 0.0, end_s: float | None = None,
                 progress: ProgressFn = _noop) -> Stems:
        if self.separator is None:
            raise AppError("Stem separation is not configured on this server.",
                           code="PROVIDER_NOT_CONFIGURED", status_code=503)
        record = self.files.get(file_id)
        source = self.files.read_bytes(record)
        sha = record.sha256 or hashlib.sha256(source).hexdigest()
        key = stem_cache_key(sha, start_s, end_s, self.separator.model)
        hit = self._cached(key)
        if hit is not None:
            progress(0.9, "stems cached")
            return hit
        section = read_section(source, start_s, end_s)
        progress(0.05, "uploading section")
        result = self.separator.separate(encode(section, "mp3"), "mp3", progress)
        stored = {name: self.files.save_audio(data, ext=ext, kind="stem",
                                              filename=f"{name}.{ext}").id
                  for name, (data, ext) in result.stems.items()}
        row = StemSet(cache_key=key, source_sha256=sha, model=result.model,
                      provider=result.provider, stems=stored)
        with self.db.session() as s:
            s.add(row)
            s.flush()
            row_id = row.id
        return Stems(row_id, stored, cached=False, provider=result.provider, model=result.model)

    def _cached(self, key: str) -> Stems | None:
        with self.db.session() as s:
            row = s.scalars(select(StemSet).where(StemSet.cache_key == key)).first()
            if row is None:
                return None
            files = dict(row.stems)
            out = Stems(row.id, files, cached=True, provider=row.provider, model=row.model)
        # A stem file deleted from storage invalidates the whole set.
        try:
            for file_id in files.values():
                self.files.get(file_id)
        except AppError:
            with self.db.session() as s:
                stale = s.get(StemSet, out.stem_set_id)
                if stale is not None:
                    s.delete(stale)
            return None
        return out

    def load(self, stems: Stems, names: tuple[str, ...]) -> Audio:
        """Sum the named stems (e.g. ACCOMPANIMENT) into one track. Stems a separator doesn't
        produce (a two-stem split has no drums/bass) are skipped."""
        present = [n for n in names if n in stems.files]
        if not present:
            raise ProviderError(f"Missing stems: {', '.join(names)}.")
        tracks = [decode(self.files.read_bytes(self.files.get(stems.files[n]))) for n in present]
        sr = tracks[0].sr
        frames = max(t.frames for t in tracks)
        channels = max(t.channels for t in tracks)
        mix = np.zeros((frames, channels), dtype=np.float32)
        for t in tracks:
            if t.sr != sr:
                raise ProviderError("Stems have mismatched sample rates.")
            t = match_length(t, frames)
            mix += t.samples if t.channels == channels else np.repeat(t.samples, channels, 1)
        return Audio(mix, sr)
