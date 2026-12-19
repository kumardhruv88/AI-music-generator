"""Singing voice conversion: re-sing an isolated vocal in the user's voice.

- HFSpaceSeedVC Seed-VC's singing model on its free ZeroGPU Space (counts against HF_TOKEN)
- ModalSeedVC   client for our self-hosted Seed-VC app on Modal (infra/modal/seed_vc_app.py)
- MockConverter deterministic local stand-in (formant-free pitch shift) for dev and tests

Wire contract with the Modal app (JSON, Bearer auth):
  POST {base}/convert       {source_b64, reference_b64, settings}  -> 202 {call_id}
  GET  {base}/result/{id}   -> 202 {status: "pending"} | 200 {audio_b64, sample_rate,
                               similarity, model}
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import httpx
import numpy as np
from scipy.signal import resample

from automix.ai.providers import RetryableProviderError
from automix.audio.io import decode, encode, from_array, match_length
from automix.errors import ProviderError
from automix.remote import (
    gradio_call,
    gradio_file,
    gradio_upload,
    raise_for_status,
    space_host,
    wait_or_timeout,
)

ProgressFn = Callable[[float, str], None]


@dataclass(frozen=True)
class ConversionSettings:
    diffusion_steps: int = 30
    cfg_rate: float = 0.7
    semitone_shift: int = 0
    f0_condition: bool = True
    auto_f0_adjust: bool = False
    length_adjust: float = 1.0

    def __post_init__(self) -> None:
        if not 4 <= self.diffusion_steps <= 100:
            raise ValueError("diffusion_steps must be 4-100")
        if not 0.0 <= self.cfg_rate <= 1.0:
            raise ValueError("cfg_rate must be 0-1")
        if not -24 <= self.semitone_shift <= 24:
            raise ValueError("semitone_shift must be -24..24")
        if not 0.5 <= self.length_adjust <= 2.0:
            raise ValueError("length_adjust must be 0.5-2")


@dataclass
class ConversionResult:
    audio: bytes  # wav
    sample_rate: int
    similarity: float | None  # speaker similarity (cosine) between output and reference
    provider: str
    model: str


class VoiceConverter(Protocol):
    name: str
    model: str

    def convert(self, source: bytes, reference: bytes, settings: ConversionSettings,
                progress: ProgressFn) -> ConversionResult: ...


def _noop(_p: float, _s: str) -> None:
    return None


@dataclass
class HFSpaceSeedVC:
    """Seed-VC singing voice conversion (44 kHz, F0-conditioned) on the authors' public
    ZeroGPU Space. Free, but limited by the account's daily GPU quota; the Space returns no
    speaker-similarity score, so the agent learns from user ratings alone."""

    token: str | None
    space: str = "Plachta/Seed-VC"
    timeout_s: float = 600.0
    transport: httpx.BaseTransport | None = None
    name: str = "hfspace-seedvc"
    model: str = "seed-vc-svc-44k"

    def payload(self, source: dict, reference: dict, settings: ConversionSettings) -> list:
        """Inputs of the Space's singing endpoint (`/predict_1`), in order."""
        return [source, reference, float(settings.diffusion_steps),
                float(settings.length_adjust), float(settings.cfg_rate), True,
                bool(settings.auto_f0_adjust), float(settings.semitone_shift)]

    def convert(self, source: bytes, reference: bytes, settings: ConversionSettings,
                progress: ProgressFn = _noop) -> ConversionResult:
        host = space_host(self.space)
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        with httpx.Client(timeout=httpx.Timeout(60, read=self.timeout_s), headers=headers,
                          transport=self.transport, follow_redirects=True) as client:
            try:
                src = gradio_upload(client, self.name, host, source, "source.flac")
                ref = gradio_upload(client, self.name, host, reference, "reference.wav")
                progress(0.1, "converting voice on the free GPU")
                out = gradio_call(client, self.name, host, "predict_1",
                                  self.payload(src, ref, settings),
                                  deadline=time.monotonic() + self.timeout_s)
                audio, _ext = gradio_file(client, self.name, host, out[-1])
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (IndexError, KeyError, TypeError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc
        if not audio:
            raise ProviderError(f"{self.name}: empty audio.")
        clip = decode(audio)
        progress(0.95, "converted")
        return ConversionResult(audio=encode(clip, "wav"), sample_rate=clip.sr, similarity=None,
                                provider=self.name, model=self.model)


@dataclass
class ModalSeedVC:
    base_url: str
    token: str
    timeout_s: float = 900.0
    poll_s: float = 3.0
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    name: str = "modal"
    model: str = "seed-vc-svc-44k"

    def convert(self, source: bytes, reference: bytes, settings: ConversionSettings,
                progress: ProgressFn = _noop) -> ConversionResult:
        base = self.base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {self.token}"}
        deadline = time.monotonic() + self.timeout_s
        payload = {"source_b64": base64.b64encode(source).decode(),
                   "reference_b64": base64.b64encode(reference).decode(),
                   "settings": asdict(settings)}
        with httpx.Client(timeout=120, transport=self.transport, headers=headers) as client:
            try:
                submit = client.post(f"{base}/convert", json=payload)
                raise_for_status(self.name, submit)
                call_id = submit.json()["call_id"]
                progress(0.1, "converting voice")
                polls = 0
                while True:
                    res = client.get(f"{base}/result/{call_id}")
                    raise_for_status(self.name, res)
                    if res.status_code == 200:
                        body: dict[str, Any] = res.json()
                        break
                    polls += 1
                    # Cold starts take ~30-60 s, so creep towards 0.85 rather than jump.
                    progress(min(0.85, 0.15 + 0.03 * polls), "converting voice")
                    wait_or_timeout(deadline, self.poll_s, self.sleep, "voice conversion")
                audio = base64.b64decode(body["audio_b64"], validate=True)
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (KeyError, ValueError, TypeError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc
        if not audio:
            raise ProviderError(f"{self.name}: empty audio.")
        sim = body.get("similarity")
        return ConversionResult(audio=audio, sample_rate=int(body.get("sample_rate") or 44100),
                                similarity=float(sim) if sim is not None else None,
                                provider=self.name, model=str(body.get("model") or self.model))


@dataclass
class MockConverter:
    """Applies only the semitone shift. Similarity is a fixed, configurable number so agent
    tests can exercise the retry path without a GPU."""

    similarity: float = 0.75
    name: str = "mock"
    model: str = "mock-vc"

    def convert(self, source: bytes, reference: bytes, settings: ConversionSettings,
                progress: ProgressFn = _noop) -> ConversionResult:
        clip = decode(source)
        x = clip.samples
        ratio = 2.0 ** (settings.semitone_shift / 12.0)
        out = from_array(x, clip.sr)
        if ratio != 1.0:  # resample = pitch and tempo shift; pad/cut back to the source length
            shifted = resample(x, max(1, round(x.shape[0] / ratio)), axis=0).astype(np.float32)
            out = match_length(from_array(shifted, clip.sr), clip.frames)
        progress(0.9, "converted")
        return ConversionResult(audio=encode(out, "wav"),
                                sample_rate=clip.sr, similarity=self.similarity,
                                provider=self.name, model=self.model)
