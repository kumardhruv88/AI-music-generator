"""Decode/encode audio and basic channel and sample-rate handling.

Convention: audio is a float32 array shaped (frames, channels) in [-1, 1], plus a sample rate.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from automix.errors import AppError

# libsndfile decodes these natively; anything else goes through ffmpeg when it is available.
NATIVE_FORMATS = {"wav", "flac", "ogg", "mp3", "aiff", "aif"}
ENCODE_FORMATS = {"wav": ("WAV", "PCM_16"), "flac": ("FLAC", "PCM_16"), "mp3": ("MP3", None)}
FFMPEG_TIMEOUT_S = 120
MAX_SANE_S = 24 * 3600


class UnsupportedAudio(AppError):
    status_code = 415
    code = "UNSUPPORTED_MEDIA"


@dataclass
class Audio:
    samples: np.ndarray  # float32, (frames, channels)
    sr: int

    @property
    def frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration(self) -> float:
        return self.frames / self.sr if self.sr else 0.0


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x[:, None] if x.ndim == 1 else x


def decode(data: bytes, ext: str | None = None) -> Audio:
    """Decode bytes to float32 audio. Raises UnsupportedAudio if nothing can read it."""
    if not data:
        raise UnsupportedAudio("The file is empty.")
    try:
        samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as native_error:
        decoded = _ffmpeg_decode(data)
        if decoded is None:
            hint = f" (.{ext})" if ext else ""
            raise UnsupportedAudio(
                f"Could not decode this audio file{hint}. Use WAV, MP3, FLAC or OGG."
            ) from native_error
        return decoded
    if samples.shape[0] == 0:
        raise UnsupportedAudio("The file contains no audio.")
    return Audio(samples, int(sr))


def find_ffmpeg() -> str | None:
    """ffmpeg on PATH, else the static binary shipped by the imageio-ffmpeg wheel (servers
    like Render have no system ffmpeg; browsers record webm/opus, which needs it)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _ffmpeg_decode(data: bytes) -> Audio | None:
    """Fallback for containers libsndfile can't read (m4a/aac/webm/opus)."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-f", "wav", "-acodec", "pcm_f32le", "pipe:1"],
            input=data, capture_output=True, timeout=FFMPEG_TIMEOUT_S, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        samples, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
    except Exception:
        return None
    return Audio(samples, int(sr)) if samples.shape[0] else None


@dataclass(frozen=True)
class Probe:
    duration: float
    sr: int
    channels: int
    ext: str  # container we detected, e.g. "wav", "mp3"


_SF_FORMAT_EXT = {"WAV": "wav", "WAVEX": "wav", "FLAC": "flac", "OGG": "ogg", "MP3": "mp3",
                  "AIFF": "aiff"}


def probe(data: bytes) -> Probe | None:
    """Read the header only (no full decode), so huge files cost no memory."""
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        return None
    if not info.samplerate or not info.frames or info.frames / info.samplerate > MAX_SANE_S:
        return None  # missing or bogus header (e.g. a streamed file with no length)
    return Probe(info.frames / info.samplerate, int(info.samplerate), int(info.channels),
                 _SF_FORMAT_EXT.get(info.format, info.format.lower()))


def transcode_to_flac(data: bytes) -> bytes | None:
    """Convert containers libsndfile can't read (m4a/aac/webm) to FLAC once, at upload time."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        return None
    # Write to a real file, not a pipe: ffmpeg seeks back to fill in the FLAC header's length,
    # which it can't do on a pipe (the stream would then claim an absurd duration).
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.flac"
        try:
            proc = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-vn",
                 "-f", "flac", str(out)],
                input=data, capture_output=True, timeout=FFMPEG_TIMEOUT_S, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or not out.is_file():
            return None
        return out.read_bytes() or None


def read_section(data: bytes, start_s: float = 0.0, end_s: float | None = None) -> Audio:
    """Decode only [start_s, end_s): a 30 s chorus of a 5 min song never loads the whole song."""
    info = probe(data)
    if info is None:
        return trim(decode(data), start_s, end_s)
    start = max(0, round(start_s * info.sr))
    stop = None if end_s is None else round(end_s * info.sr)
    if stop is not None and stop <= start:
        raise AppError("The selected section is empty.", code="INVALID_PARAMS", status_code=400)
    samples, sr = sf.read(io.BytesIO(data), start=start, stop=stop, dtype="float32",
                          always_2d=True)
    if samples.shape[0] == 0:
        raise AppError("The selected section is outside the track.", code="INVALID_PARAMS",
                       status_code=400)
    return Audio(samples, int(sr))


def encode(audio: Audio, fmt: str = "wav") -> bytes:
    if fmt not in ENCODE_FORMATS:
        raise ValueError(f"Unsupported output format: {fmt}")
    container, subtype = ENCODE_FORMATS[fmt]
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(audio.samples, -1.0, 1.0), audio.sr, format=container,
             subtype=subtype)
    return buffer.getvalue()


def to_mono(audio: Audio) -> Audio:
    return Audio(audio.samples.mean(axis=1, keepdims=True), audio.sr)


def to_channels(audio: Audio, channels: int) -> Audio:
    if audio.channels == channels:
        return audio
    if channels == 1:
        return to_mono(audio)
    mono = audio.samples.mean(axis=1, keepdims=True)
    return Audio(np.repeat(mono, channels, axis=1), audio.sr)


def resample(audio: Audio, sr: int) -> Audio:
    if audio.sr == sr:
        return audio
    g = gcd(audio.sr, sr)
    out = resample_poly(audio.samples, sr // g, audio.sr // g, axis=0)
    return Audio(out.astype(np.float32, copy=False), sr)


def conform(audio: Audio, sr: int, channels: int) -> Audio:
    """Bring audio to a target rate and channel count (used before mixing stems)."""
    return to_channels(resample(audio, sr), channels)


def trim(audio: Audio, start_s: float = 0.0, end_s: float | None = None) -> Audio:
    start = max(0, round(start_s * audio.sr))
    end = audio.frames if end_s is None else min(audio.frames, round(end_s * audio.sr))
    if end <= start:
        raise AppError("The selected section is empty.", code="INVALID_PARAMS", status_code=400)
    return Audio(audio.samples[start:end].copy(), audio.sr)


def silence(seconds: float, sr: int, channels: int) -> Audio:
    return Audio(np.zeros((int(seconds * sr), channels), dtype=np.float32), sr)


def match_length(audio: Audio, frames: int) -> Audio:
    """Pad with silence or cut so stems line up sample-accurately."""
    if audio.frames == frames:
        return audio
    if audio.frames > frames:
        return Audio(audio.samples[:frames], audio.sr)
    pad = np.zeros((frames - audio.frames, audio.channels), dtype=np.float32)
    return Audio(np.concatenate([audio.samples, pad]), audio.sr)


def from_array(x: np.ndarray, sr: int) -> Audio:
    """Wrap a 1-D (mono) or 2-D (frames, channels) array."""
    return Audio(_as_2d(x), sr)
