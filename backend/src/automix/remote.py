"""Shared helpers for calling remote GPU/AI services over HTTP (music, separation, voice)."""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from urllib.parse import urlparse

import httpx

from automix.ai.providers import RetryableProviderError
from automix.errors import ProviderError

MAX_AUDIO_BYTES = 150 * 1024 * 1024
EXT_BY_MIME = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
               "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/flac": "flac",
               "audio/x-flac": "flac", "audio/ogg": "ogg"}
MIME_BY_EXT = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac", "ogg": "audio/ogg"}


def raise_for_status(provider: str, response: httpx.Response) -> None:
    """429/5xx -> retryable (failover/backoff); other 4xx -> fatal for this provider."""
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableProviderError(f"{provider}: HTTP {response.status_code}")
    if response.status_code >= 400:
        if not response.is_stream_consumed:
            response.read()  # streamed responses must be read before .text is available
        detail = " ".join(response.text.split())[:200]
        raise ProviderError(f"{provider}: HTTP {response.status_code} {detail}")


def download_audio(client: httpx.Client, provider: str, url: str,
                   headers: dict[str, str] | None = None) -> tuple[bytes, str]:
    """Stream a result file with a hard size cap. Returns (bytes, extension)."""
    with client.stream("GET", url, headers=headers or {}) as response:
        raise_for_status(provider, response)
        chunks, size = [], 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > MAX_AUDIO_BYTES:
                raise ProviderError(f"{provider}: audio file is larger than allowed.")
            chunks.append(chunk)
        mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
    path = urlparse(url).path
    path_ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    ext = EXT_BY_MIME.get(mime) or (path_ext if path_ext in MIME_BY_EXT else "wav")
    return b"".join(chunks), ext


def wait_or_timeout(deadline: float, interval: float, sleep: Callable[[float], None],
                    what: str = "the provider") -> None:
    if time.monotonic() > deadline:
        raise RetryableProviderError(f"{what} timed out.")
    sleep(interval)


def data_uri(data: bytes, ext: str) -> str:
    """Inline file input (fal accepts base64 data URIs), used when the API has no public URL."""
    mime = MIME_BY_EXT.get(ext, "application/octet-stream")
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"
