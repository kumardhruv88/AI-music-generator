"""Audio-in models on free Hugging Face ZeroGPU Spaces (calls count against HF_TOKEN's quota).

- AceAudio2Audio      ACE-Step v1 (3.5B) Audio2Audio: re-renders a clip in a new style while
                      keeping its structure; `strength` is how closely it follows the original.
- SpaceVocalSplitter  vocal / instrumental split (MDX / Roformer models) on a separator Space.

Both raise SpaceQuotaExceeded when the day's free GPU minutes are used up, so callers can fall
back to the on-server DSP versions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from automix.ai.providers import RetryableProviderError
from automix.errors import ProviderError
from automix.remote import (
    QUOTA_MARKERS,
    SpaceQuotaExceeded,
    gradio_call,
    gradio_file,
    gradio_upload,
    space_host,
)


def gpu_reason(exc: Exception) -> str:
    """A short, user-facing reason for a failed free-GPU call (no raw provider payloads)."""
    text = str(getattr(exc, "detail", "") or exc).lower()
    if isinstance(exc, SpaceQuotaExceeded) or any(m in text for m in QUOTA_MARKERS):
        return "today's free GPU quota is used up"
    if "timed out" in text:
        return "the free GPU timed out"
    return "the free GPU is busy right now"


class Restyler(Protocol):
    name: str
    model: str

    def restyle(self, audio: bytes, ext: str, caption: str, duration: float,
                strength: float, seed: int | None = None) -> tuple[bytes, str]: ...


class VocalSplitter(Protocol):
    name: str
    model: str

    def split(self, audio: bytes, ext: str) -> tuple[tuple[bytes, str], tuple[bytes, str]]:
        """-> ((vocals, ext), (instrumental, ext))"""
        ...


def _client(token: str | None, timeout_s: float, transport: httpx.BaseTransport | None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.Client(timeout=httpx.Timeout(60, read=timeout_s), headers=headers,
                        transport=transport, follow_redirects=True)


@dataclass
class AceAudio2Audio:
    token: str | None
    space: str = "ACE-Music/ACE-Step"
    steps: int = 60
    timeout_s: float = 300.0
    transport: httpx.BaseTransport | None = None
    name: str = "hfspace-ace-a2a"
    model: str = "ace-step-v1-3.5b"

    def payload(self, ref: dict, caption: str, duration: float, strength: float,
                seed: int | None) -> list:
        """Inputs of the Space's `/__call__` endpoint, in order."""
        return [float(duration), caption, "[instrumental]", int(self.steps), 15.0, "euler",
                "apg", 10.0, None if seed is None else str(seed), 0.5, 0.0, 3.0, True, False,
                True, None, 0.0, 0.0, True, float(min(1.0, max(0.0, strength))), ref, "none"]

    def restyle(self, audio: bytes, ext: str, caption: str, duration: float,
                strength: float, seed: int | None = None) -> tuple[bytes, str]:
        host = space_host(self.space)
        with _client(self.token, self.timeout_s, self.transport) as client:
            try:
                ref = gradio_upload(client, self.name, host, audio, f"reference.{ext}")
                out = gradio_call(client, self.name, host, "__call__",
                                  self.payload(ref, caption, duration, strength, seed),
                                  deadline=time.monotonic() + self.timeout_s)
                return gradio_file(client, self.name, host, out[0])
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (IndexError, KeyError, TypeError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc


# Effect controls of the separator Space, left at its defaults (effects are switched off).
_SEPARATOR_DEFAULTS = [False, False, False, False, 0.15, 0.7, 0.8, 0.2, 0.0, 0.0, -15, 4.0,
                       1.0, 100, 0, 120, 11000, 0.1, 0.5, 0.25, -15, 4.0, 15, 60, 0, "WAV"]


@dataclass
class SpaceVocalSplitter:
    token: str | None
    space: str = "r3gm/Audio_separator"
    timeout_s: float = 300.0
    transport: httpx.BaseTransport | None = None
    name: str = "hfspace-separator"
    model: str = "mdx-roformer"

    def split(self, audio: bytes, ext: str) -> tuple[tuple[bytes, str], tuple[bytes, str]]:
        host = space_host(self.space)
        with _client(self.token, self.timeout_s, self.transport) as client:
            try:
                media = gradio_upload(client, self.name, host, audio, f"song.{ext}")
                out = gradio_call(client, self.name, host, "sound_separate",
                                  [media, ["vocal", "background"], *_SEPARATOR_DEFAULTS],
                                  deadline=time.monotonic() + self.timeout_s)
                files = out[0] if out and isinstance(out[0], list) else out
                named = {_stem_name(f): f for f in files}
                if "vocals" not in named or "instrumental" not in named:
                    if len(files) < 2:
                        raise ProviderError(f"{self.name}: expected two stems.")
                    named = {"vocals": files[0], "instrumental": files[1]}
                return (gradio_file(client, self.name, host, named["vocals"]),
                        gradio_file(client, self.name, host, named["instrumental"]))
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (IndexError, KeyError, TypeError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc


def _stem_name(item) -> str:
    raw = item.get("orig_name") or item.get("path") or "" if isinstance(item, dict) else str(item)
    name = raw.lower().rsplit("/", 1)[-1]
    if "instrument" in name or "background" in name or "no_vocal" in name:
        return "instrumental"
    if "vocal" in name:
        return "vocals"
    return name
