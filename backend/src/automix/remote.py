"""Shared helpers for calling remote GPU/AI services over HTTP (music, separation, voice)."""

from __future__ import annotations

import base64
import json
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


# ── Hugging Face Spaces (Gradio) ─────────────────────────────────────────────
QUOTA_MARKERS = ("quota", "zerogpu", "gpu task aborted", "no gpu was available")


class SpaceQuotaExceeded(RetryableProviderError):
    """The free ZeroGPU allowance is used up (resets daily): try another provider or wait."""


def space_host(space_id: str) -> str:
    """'victor/ace-step-jam' -> 'https://victor-ace-step-jam.hf.space'."""
    if space_id.startswith("http"):
        return space_id.rstrip("/")
    slug = space_id.lower().replace("/", "-").replace(".", "-").replace("_", "-")
    return f"https://{slug}.hf.space"


def gradio_call(client: httpx.Client, provider: str, host: str, api_name: str, data: list,
                *, deadline: float) -> list:
    """Run a named Gradio endpoint through its REST API (POST then read the SSE stream).

    Gradio streams `event: <name>` / `data: <json>` pairs; `complete` carries the outputs,
    `error` carries a message (or null when the Space hides errors)."""
    api = api_name.strip("/")
    submit = client.post(f"{host}/gradio_api/call/{api}", json={"data": data})
    raise_for_status(provider, submit)
    event_id = submit.json()["event_id"]
    event: str | None = None
    with client.stream("GET", f"{host}/gradio_api/call/{api}/{event_id}") as stream:
        raise_for_status(provider, stream)
        for line in stream.iter_lines():
            if time.monotonic() > deadline:
                raise RetryableProviderError(f"{provider}: timed out.")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event in ("complete", "error"):
                payload = line[5:].strip()
                if event == "complete":
                    out = json.loads(payload)
                    if not isinstance(out, list):
                        raise ProviderError(f"{provider}: unexpected output.")
                    return out
                message = "" if payload in ("", "null") else payload.strip('"')[:300]
                if any(m in message.lower() for m in QUOTA_MARKERS):
                    raise SpaceQuotaExceeded(f"{provider}: free GPU quota reached ({message}).")
                # Spaces that hide errors return null; a busy/restarting Space is transient.
                raise RetryableProviderError(f"{provider}: Space error ({message or 'hidden'}).")
    raise RetryableProviderError(f"{provider}: stream ended without a result.")


def decode_data_url(value: str) -> tuple[bytes, str]:
    """'data:audio/wav;base64,....' -> (bytes, 'wav')."""
    header, _, body = value.partition(",")
    if not header.startswith("data:") or ";base64" not in header:
        raise ProviderError("expected a base64 data URL")
    mime = header[5:].split(";")[0].lower()
    return base64.b64decode(body, validate=True), EXT_BY_MIME.get(mime, "wav")


def gradio_upload(client: httpx.Client, provider: str, host: str, data: bytes,
                  filename: str) -> dict:
    """Upload a file to a Gradio Space; returns the FileData dict its endpoints accept."""
    res = client.post(f"{host}/gradio_api/upload", files={"files": (filename, data)})
    raise_for_status(provider, res)
    paths = res.json()
    if not isinstance(paths, list) or not paths:
        raise ProviderError(f"{provider}: upload failed.")
    return {"path": paths[0], "orig_name": filename, "meta": {"_type": "gradio.FileData"}}


def gradio_file(client: httpx.Client, provider: str, host: str, value) -> tuple[bytes, str]:
    """Fetch a Gradio file output (FileData dict, path, URL or data URL) -> (bytes, extension)."""
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, str) and value.startswith("data:"):
        return decode_data_url(value)
    if isinstance(value, dict) and (value.get("url") or value.get("path")):
        url = value.get("url") or f"{host}/gradio_api/file={value['path']}"
    elif isinstance(value, str) and value:
        url = value if value.startswith("http") else f"{host}/gradio_api/file={value}"
    else:
        raise ProviderError(f"{provider}: unexpected file output.")
    return download_audio(client, provider, url)
