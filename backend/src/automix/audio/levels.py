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


def limit(audio: Audio, ceiling_db: float = -1.0, lookahead_ms: float = 5.0,
          release_ms: float = 80.0) -> Audio:
    """Look-ahead peak limiter with exponential release.

    Gain is computed per 64-sample block: each block's required gain (ceiling / peak) is
    min-held across the look-ahead so the gain is already down when the peak arrives, then a
    one-pole release lets it recover smoothly. The block gains are interpolated per sample and
    lightly smoothed; a final clip catches interpolation rounding."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    x = audio.samples
    if not x.size:
        return audio
    block = 64
    ceiling = db_to_gain(ceiling_db)
    n = x.shape[0]
    peak = np.abs(x).max(axis=1)
    padded = np.pad(peak, (0, (-n) % block))
    block_peak = padded.reshape(-1, block).max(axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(block_peak, 1e-12))
    look_blocks = max(1, round(lookahead_ms / 1000 * audio.sr / block))
    need = minimum_filter1d(need, size=2 * look_blocks + 1, mode="nearest")
    coef = 1.0 - np.exp(-block / (release_ms / 1000 * audio.sr))
    gain = np.empty_like(need)
    g = 1.0
    for i, target in enumerate(need):  # instant attack, exponential release
        g = target if target < g else g + (target - g) * coef
        gain[i] = g
    per_sample = np.interp(np.arange(n), np.arange(gain.size) * block + block / 2, gain)
    per_sample = uniform_filter1d(per_sample, size=block, mode="nearest")
    out = x * per_sample[:, None].astype(np.float32)
    np.clip(out, -ceiling, ceiling, out=out)
    return Audio(out.astype(np.float32), audio.sr)


def master(audio: Audio, target_lufs: float = -14.0, ceiling_db: float = -1.0) -> Audio:
    """Gain to the loudness target, then limit peaks: loud *and* clean, unlike normalize()."""
    if lufs(audio) <= SILENCE_DB:
        return audio
    gain_db, out = 0.0, audio
    for _ in range(4):  # limiting lowers loudness, so re-measure and push the shortfall
        gain_db = min(gain_db + target_lufs - lufs(out), 24.0)
        out = limit(apply_gain(audio, gain_db), ceiling_db)
        if abs(lufs(out) - target_lufs) < 0.3:
            break
    return out
