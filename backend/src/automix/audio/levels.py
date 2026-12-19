"""Levels, loudness, gain and fades."""

from __future__ import annotations

import numpy as np
import pyloudnorm

from automix.audio.io import Audio

SILENCE_DB = -120.0


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))


def gain_to_db(gain: float) -> float:
    return float(20 * np.log10(gain)) if gain > 0 else SILENCE_DB


def peak_db(audio: Audio) -> float:
    return gain_to_db(float(np.max(np.abs(audio.samples))) if audio.frames else 0.0)


def rms_db(audio: Audio) -> float:
    return gain_to_db(float(np.sqrt(np.mean(np.square(audio.samples)))) if audio.frames else 0.0)


def lufs(audio: Audio) -> float:
    """Integrated loudness (ITU-R BS.1770). Very short or silent audio returns SILENCE_DB."""
    if audio.duration < 0.4:
        return SILENCE_DB
    value = pyloudnorm.Meter(audio.sr).integrated_loudness(audio.samples.astype(np.float64))
    return float(value) if np.isfinite(value) else SILENCE_DB


def apply_gain(audio: Audio, db: float) -> Audio:
    return Audio((audio.samples * db_to_gain(db)).astype(np.float32), audio.sr)


def normalize(audio: Audio, target_lufs: float = -14.0, peak_ceiling_db: float = -1.0) -> Audio:
    """Loudness-normalise without clipping: the gain is capped so peaks stay under the ceiling.

    A real true-peak limiter arrives with the mix engine (Phase E); a capped gain is enough for
    single renders and never distorts.
    """
    loudness = lufs(audio)
    if loudness <= SILENCE_DB:
        return audio
    gain = target_lufs - loudness
    headroom = peak_ceiling_db - peak_db(audio)
    return apply_gain(audio, min(gain, headroom))


def fade(audio: Audio, fade_in_s: float = 0.0, fade_out_s: float = 0.0) -> Audio:
    """Equal-power (sine) fades, which sound smoother than linear ones."""
    out = audio.samples.copy()
    n_in = min(audio.frames, int(fade_in_s * audio.sr))
    n_out = min(audio.frames, int(fade_out_s * audio.sr))
    if n_in > 0:
        out[:n_in] *= np.sin(np.linspace(0, np.pi / 2, n_in, dtype=np.float32))[:, None]
    if n_out > 0:
        out[-n_out:] *= np.cos(np.linspace(0, np.pi / 2, n_out, dtype=np.float32))[:, None]
    return Audio(out, audio.sr)
