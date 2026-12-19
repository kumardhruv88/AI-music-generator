"""Levels, loudness, gain and fades."""

from __future__ import annotations

import numpy as np
import pyloudnorm
from scipy.signal import lfilter, lfilter_zi

from automix.audio.io import Audio

SILENCE_DB = -120.0
CHUNK_S = 5.0  # long-audio work runs in chunks of this size, so memory stays flat


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))


def gain_to_db(gain: float) -> float:
    return float(20 * np.log10(gain)) if gain > 0 else SILENCE_DB


def peak_db(audio: Audio) -> float:
    return gain_to_db(float(np.max(np.abs(audio.samples))) if audio.frames else 0.0)


def rms_db(audio: Audio) -> float:
    return gain_to_db(float(np.sqrt(np.mean(np.square(audio.samples)))) if audio.frames else 0.0)


def lufs(audio: Audio) -> float:
    """Integrated loudness (ITU-R BS.1770-4), gated like pyloudnorm but streamed: the K-weighting
    filters run chunk by chunk and only 100 ms energies are kept, so a 5-minute stereo mix costs
    a few MB instead of several float64 copies of the whole track (the free server has 512 MB).
    Very short or silent audio returns SILENCE_DB."""
    if audio.duration < 0.4:
        return SILENCE_DB
    sr, x = audio.sr, audio.samples
    stages = [(f.b, f.a) for f in pyloudnorm.Meter(sr)._filters.values()]
    sub = int(0.1 * sr)  # 100 ms sub-blocks; a 400 ms gating block is 4 of them (75 % overlap)
    chunk = max(sub, int(CHUNK_S * sr) // sub * sub)
    n_sub = x.shape[0] // sub
    energy = np.zeros(n_sub)
    for ch in range(x.shape[1]):
        states = [lfilter_zi(b, a) * 0.0 for b, a in stages]
        for start in range(0, n_sub * sub, chunk):
            y = x[start: min(start + chunk, n_sub * sub), ch].astype(np.float64)
            for k, (b, a) in enumerate(stages):
                y, states[k] = lfilter(b, a, y, zi=states[k])
            energy[start // sub: start // sub + y.size // sub] += \
                np.square(y).reshape(-1, sub).sum(axis=1)
    if n_sub < 4:
        return SILENCE_DB
    z = (energy[:-3] + energy[1:-2] + energy[2:-1] + energy[3:]) / (4 * sub)
    with np.errstate(divide="ignore"):
        block = -0.691 + 10 * np.log10(z)
    gated = z[block >= -70.0]
    if not gated.size:
        return SILENCE_DB
    relative = -0.691 + 10 * np.log10(gated.mean()) - 10.0
    gated = z[(block > relative) & (block >= -70.0)]
    value = -0.691 + 10 * np.log10(gated.mean()) if gated.size else SILENCE_DB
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
          release_ms: float = 80.0, *, inplace: bool = False) -> Audio:
    """Look-ahead peak limiter with exponential release.

    Gain is computed per 64-sample block: each block's required gain (ceiling / peak) is
    min-held across the look-ahead so the gain is already down when the peak arrives, then a
    one-pole release lets it recover smoothly. The block gains are interpolated per sample and
    lightly smoothed; a final clip catches interpolation rounding. With inplace=True a float32
    input is overwritten instead of copied (saves one full-track buffer)."""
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
    # Per-sample gain is built chunk by chunk (with a block of margin for the smoothing), so the
    # limiter never holds more than one chunk of float64 alongside the output.
    centres = np.arange(gain.size) * block + block / 2
    out = x if inplace and x.dtype == np.float32 else np.empty_like(x, dtype=np.float32)
    step = int(CHUNK_S * audio.sr)
    for start in range(0, n, step):
        end = min(n, start + step)
        lo, hi = max(0, start - block), min(n, end + block)
        g = uniform_filter1d(np.interp(np.arange(lo, hi), centres, gain), size=block,
                             mode="nearest")[start - lo: start - lo + end - start]
        np.multiply(x[start:end], g[:, None], out=out[start:end], casting="unsafe")
    np.clip(out, -ceiling, ceiling, out=out)
    return Audio(out, audio.sr)


def master(audio: Audio, target_lufs: float = -14.0, ceiling_db: float = -1.0) -> Audio:
    """Gain to the loudness target, then limit peaks: loud *and* clean, unlike normalize()."""
    if lufs(audio) <= SILENCE_DB:
        return audio
    gain_db, out = 0.0, audio
    for _ in range(4):  # limiting lowers loudness, so re-measure and push the shortfall
        gain_db = min(gain_db + target_lufs - lufs(out), 24.0)
        out = None  # free the previous attempt before rendering the next one
        out = limit(apply_gain(audio, gain_db), ceiling_db, inplace=True)
        if abs(lufs(out) - target_lufs) < 0.3:
            break
    return out
