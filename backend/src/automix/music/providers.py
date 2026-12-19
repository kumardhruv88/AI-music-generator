"""Music generation providers. All run on remote GPUs except the local mock synth.

- FalAceStepProvider      fal.ai queue API, model fal-ai/ace-step-1.5 (pay per second)
- ReplicateAceStepProvider Replicate predictions API (same model, failover)
- AceStepServerProvider   self-hosted ACE-Step 1.5 API server (e.g. on Modal's free credit)
- MockMusicProvider       deterministic numpy beat for local development and tests
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx
import numpy as np
import soundfile as sf

from automix.ai.providers import RetryableProviderError
from automix.errors import ProviderError
from automix.music.schemas import MusicRequest, MusicResult

ProgressFn = Callable[[float, str], None]
MAX_AUDIO_BYTES = 150 * 1024 * 1024
_EXT_BY_MIME = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
                "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/flac": "flac",
                "audio/x-flac": "flac", "audio/ogg": "ogg"}


class MusicProvider(Protocol):
    name: str
    model: str

    def generate(self, req: MusicRequest, progress: ProgressFn) -> MusicResult: ...


def _raise_for_status(provider: str, response: httpx.Response) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableProviderError(f"{provider}: HTTP {response.status_code}")
    if response.status_code >= 400:
        detail = " ".join(response.text.split())[:200]
        raise ProviderError(f"{provider}: HTTP {response.status_code} {detail}")


def _download(client: httpx.Client, provider: str, url: str,
              headers: dict[str, str] | None = None) -> tuple[bytes, str]:
    with client.stream("GET", url, headers=headers or {}) as response:
        _raise_for_status(provider, response)
        chunks, size = [], 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > MAX_AUDIO_BYTES:
                raise ProviderError(f"{provider}: audio file is larger than allowed.")
            chunks.append(chunk)
        mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
    path_ext = urlparse(url).path.rsplit(".", 1)[-1].lower() if "." in urlparse(url).path else ""
    ext = _EXT_BY_MIME.get(mime) or (path_ext if path_ext in {"wav", "mp3", "flac", "ogg"}
                                     else "wav")
    return b"".join(chunks), ext


def _poll(deadline: float, interval: float, sleep: Callable[[float], None]) -> None:
    if time.monotonic() > deadline:
        raise RetryableProviderError("music generation timed out at the provider.")
    sleep(interval)


@dataclass
class FalAceStepProvider:
    api_key: str
    model_id: str = "fal-ai/ace-step-1.5"
    timeout_s: float = 900.0
    poll_s: float = 2.0
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    name: str = "fal"

    @property
    def model(self) -> str:
        return self.model_id

    def _payload(self, req: MusicRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": req.caption,
            "lyrics": req.lyrics,
            "duration": req.duration,
            "thinking": req.thinking,
            "num_outputs": 1,
        }
        optional = {"bpm": req.bpm, "key_scale": req.key_scale, "seed": req.seed,
                    "num_inference_steps": req.inference_steps,
                    "guidance_scale": req.guidance_scale,
                    "vocal_language": None if req.instrumental else req.vocal_language}
        payload.update({k: v for k, v in optional.items() if v is not None})
        return payload

    def generate(self, req: MusicRequest, progress: ProgressFn) -> MusicResult:
        headers = {"Authorization": f"Key {self.api_key}", "Content-Type": "application/json"}
        deadline = time.monotonic() + self.timeout_s
        with httpx.Client(timeout=60, transport=self.transport, headers=headers) as client:
            try:
                submit = client.post(f"https://queue.fal.run/{self.model_id}",
                                     json=self._payload(req))
                _raise_for_status(self.name, submit)
                ticket = submit.json()
                status_url, response_url = ticket["status_url"], ticket["response_url"]
                progress(0.15, "queued")
                while True:
                    status = client.get(status_url)
                    _raise_for_status(self.name, status)
                    state = status.json().get("status")
                    if state == "COMPLETED":
                        break
                    progress(0.3 if state == "IN_QUEUE" else 0.55,
                             "queued" if state == "IN_QUEUE" else "generating")
                    _poll(deadline, self.poll_s, self.sleep)
                result = client.get(response_url)
                _raise_for_status(self.name, result)
                body = result.json()
                audio_url = (body.get("audio") or {}).get("url") or (
                    (body.get("audios") or [{}])[0].get("audio", {}).get("url"))
                if not audio_url:
                    raise ProviderError(f"{self.name}: response has no audio URL.")
                progress(0.85, "downloading")
                audio, ext = _download(client, self.name, audio_url)
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (KeyError, ValueError, TypeError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc
        seeds = [a.get("seed") for a in body.get("audios") or [] if isinstance(a, dict)]
        return MusicResult(
            audio=audio, ext=ext, provider=self.name, model=self.model_id,
            seed=body.get("seed") or (seeds[0] if seeds else req.seed),
            bpm=_int_or_none(body.get("bpm")) or req.bpm,
            key_scale=body.get("key_scale") or req.key_scale,
            duration=_float_or_none(body.get("duration")),
            extra={"enhanced_prompt": body.get("enhanced_prompt")},
        )


@dataclass
class ReplicateAceStepProvider:
    api_token: str
    version: str = (
        "fishaudio/ace-step-1.5:"
        "4469141c115f136a809884f6ccde7c9cd54f76e32f7621d137667cefa80f1fbe"
    )
    timeout_s: float = 900.0
    poll_s: float = 2.0
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    name: str = "replicate"

    @property
    def model(self) -> str:
        return self.version.split(":")[0]

    def generate(self, req: MusicRequest, progress: ProgressFn) -> MusicResult:
        headers = {"Authorization": f"Bearer {self.api_token}", "Prefer": "wait=30"}
        inputs: dict[str, Any] = {
            "prompt": req.caption, "lyrics": req.lyrics, "duration": req.duration,
            "thinking": req.thinking, "batch_size": 1, "audio_format": req.audio_format,
            "seed": req.seed if req.seed is not None else -1,
        }
        optional = {"bpm": req.bpm, "key_scale": req.key_scale,
                    "inference_steps": req.inference_steps, "guidance_scale": req.guidance_scale}
        inputs.update({k: v for k, v in optional.items() if v is not None})
        deadline = time.monotonic() + self.timeout_s
        with httpx.Client(timeout=90, transport=self.transport, headers=headers) as client:
            try:
                resp = client.post("https://api.replicate.com/v1/predictions",
                                   json={"version": self.version, "input": inputs})
                _raise_for_status(self.name, resp)
                prediction = resp.json()
                while prediction.get("status") not in {"succeeded", "failed", "canceled"}:
                    progress(0.5, "generating")
                    _poll(deadline, self.poll_s, self.sleep)
                    poll = client.get(prediction["urls"]["get"])
                    _raise_for_status(self.name, poll)
                    prediction = poll.json()
                if prediction["status"] != "succeeded":
                    raise ProviderError(
                        f"{self.name}: generation {prediction['status']}: "
                        f"{str(prediction.get('error'))[:200]}")
                output = prediction.get("output")
                url = output[0] if isinstance(output, list) else output
                if not isinstance(url, str):
                    raise ProviderError(f"{self.name}: response has no audio URL.")
                progress(0.85, "downloading")
                audio, ext = _download(client, self.name, url,
                                       {"Authorization": f"Bearer {self.api_token}"})
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (KeyError, ValueError, TypeError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc
        return MusicResult(audio=audio, ext=ext, provider=self.name, model=self.model,
                           seed=req.seed, bpm=req.bpm, key_scale=req.key_scale)


@dataclass
class AceStepServerProvider:
    """Talks to the official ACE-Step 1.5 API server (`acestep-api`), wherever it is hosted."""

    base_url: str
    api_key: str | None = None
    timeout_s: float = 900.0
    poll_s: float = 2.0
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    name: str = "acestep"
    model: str = "ace-step-1.5-turbo"

    def generate(self, req: MusicRequest, progress: ProgressFn) -> MusicResult:
        base = self.base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload: dict[str, Any] = {
            "prompt": req.caption, "lyrics": req.lyrics, "audio_duration": req.duration,
            "vocal_language": req.vocal_language, "thinking": req.thinking, "batch_size": 1,
            "audio_format": req.audio_format, "use_random_seed": req.seed is None,
            "seed": req.seed if req.seed is not None else -1,
        }
        optional = {"bpm": req.bpm, "key_scale": req.key_scale,
                    "inference_steps": req.inference_steps, "guidance_scale": req.guidance_scale}
        payload.update({k: v for k, v in optional.items() if v is not None})
        deadline = time.monotonic() + self.timeout_s
        with httpx.Client(timeout=60, transport=self.transport, headers=headers) as client:
            try:
                resp = client.post(f"{base}/release_task", json=payload)
                _raise_for_status(self.name, resp)
                task_id = resp.json()["data"]["task_id"]
                progress(0.15, "queued")
                while True:
                    poll = client.post(f"{base}/query_result", json={"task_id_list": [task_id]})
                    _raise_for_status(self.name, poll)
                    item = poll.json()["data"][0]
                    if item["status"] == 1:
                        break
                    if item["status"] == 2:
                        raise ProviderError(f"{self.name}: generation failed: "
                                            f"{str(item.get('error'))[:200]}")
                    progress(0.5, item.get("stage") or "generating")
                    _poll(deadline, self.poll_s, self.sleep)
                audios = item["result"]
                audios = json.loads(audios) if isinstance(audios, str) else audios
                first = audios[0]
                progress(0.85, "downloading")
                audio, ext = _download(client, self.name, base + first["file"])
            except httpx.HTTPError as exc:
                raise RetryableProviderError(f"{self.name}: network error ({exc!s}).") from exc
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                raise ProviderError(f"{self.name}: unexpected response ({exc!s}).") from exc
        metas = first.get("metas") or {}
        seed_value = str(first.get("seed_value") or "").split(",")[0]
        return MusicResult(
            audio=audio, ext=ext or req.audio_format, provider=self.name,
            model=first.get("dit_model") or self.model,
            seed=_int_or_none(seed_value) if seed_value else req.seed,
            bpm=_int_or_none(metas.get("bpm")) or req.bpm,
            key_scale=metas.get("keyscale") if metas.get("keyscale") not in (None, "N/A")
            else req.key_scale,
            duration=_float_or_none(metas.get("duration")))


@dataclass
class MockMusicProvider:
    """Synthesises a simple drum-and-chord loop. For local development only (no GPU, no keys)."""

    name: str = "mock"
    model: str = "mock-synth"
    sample_rate: int = 44100

    def generate(self, req: MusicRequest, progress: ProgressFn) -> MusicResult:
        progress(0.3, "synthesising")
        sr, bpm = self.sample_rate, req.bpm or 100
        n = int(req.duration * sr)
        t = np.arange(n) / sr
        beat = 60.0 / bpm
        out = np.zeros(n, dtype=np.float32)
        for i in range(int(req.duration / (beat / 2)) + 1):  # 8th-note grid
            start = int(i * beat / 2 * sr)
            if start >= n:
                break
            seg = min(n - start, int(0.25 * sr))
            env = np.exp(-np.arange(seg) / (0.05 * sr)).astype(np.float32)
            if i % 2 == 0:  # kick on every beat
                freq = np.linspace(120, 45, seg)
                out[start:start + seg] += 0.8 * env * np.sin(2 * np.pi * np.cumsum(freq) / sr)
            hat = np.random.default_rng(i).standard_normal(seg).astype(np.float32)
            out[start:start + seg] += 0.08 * env[:seg] ** 4 * hat
        root = 220.0 if (req.key_scale or "A Minor").endswith("Minor") else 261.63
        third = root * (1.1892 if (req.key_scale or "Minor").endswith("Minor") else 1.2599)
        pad = sum(np.sin(2 * np.pi * f * t) for f in (root, third, root * 1.4983)) / 3
        out += (0.12 * pad).astype(np.float32)
        out /= max(1.0, float(np.abs(out).max()) / 0.9)
        buffer = io.BytesIO()
        sf.write(buffer, np.stack([out, out], axis=1), sr, format="WAV", subtype="PCM_16")
        progress(0.9, "encoding")
        return MusicResult(audio=buffer.getvalue(), ext="wav", provider=self.name,
                           model=self.model, seed=req.seed or 0, bpm=bpm,
                           key_scale=req.key_scale or "A Minor", duration=req.duration)


def _int_or_none(value: object) -> int | None:
    try:
        return round(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _float_or_none(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
