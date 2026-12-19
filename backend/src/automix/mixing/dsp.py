"""Mixing DSP: RBJ-cookbook EQ, Linkwitz-Riley band split, panning and a WSOLA time-stretcher.

All numpy/scipy; audio arrays are (frames, channels) float32.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

CHUNK = 220_500  # 5 s at 44.1 kHz: long filters run in chunks so memory stays flat


def _biquad_sos(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.concatenate([b / a[0], a / a[0]])[None, :]


def shelf(sr: int, freq: float, gain_db: float, kind: str) -> np.ndarray:
    """RBJ low/high shelf (slope 1) as one SOS section."""
    amp = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    cos, alpha = np.cos(w0), np.sin(w0) / 2 * np.sqrt(2)
    sq = 2 * np.sqrt(amp) * alpha
    if kind == "low":
        b = amp * np.array([(amp + 1) - (amp - 1) * cos + sq, 2 * ((amp - 1) - (amp + 1) * cos),
                            (amp + 1) - (amp - 1) * cos - sq])
        a = np.array([(amp + 1) + (amp - 1) * cos + sq, -2 * ((amp - 1) + (amp + 1) * cos),
                      (amp + 1) + (amp - 1) * cos - sq])
    else:
        b = amp * np.array([(amp + 1) + (amp - 1) * cos + sq, -2 * ((amp - 1) + (amp + 1) * cos),
                            (amp + 1) + (amp - 1) * cos - sq])
        a = np.array([(amp + 1) - (amp - 1) * cos + sq, 2 * ((amp - 1) - (amp + 1) * cos),
                      (amp + 1) - (amp - 1) * cos - sq])
    return _biquad_sos(b, a)


def peaking(sr: int, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    amp = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * amp, -2 * np.cos(w0), 1 - alpha * amp])
    a = np.array([1 + alpha / amp, -2 * np.cos(w0), 1 - alpha / amp])
    return _biquad_sos(b, a)


def apply_sos(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Filter a whole track chunk by chunk (filter state carried across), writing float32, so
    a long stereo track never needs a full float64 copy."""
    out = np.empty(x.shape, dtype=np.float32)
    zi = np.zeros((sos.shape[0], 2, *x.shape[1:]))
    for start in range(0, x.shape[0], CHUNK):
        y, zi = sosfilt(sos, x[start: start + CHUNK], axis=0, zi=zi)
        out[start: start + CHUNK] = y
    return out


def tone(x: np.ndarray, sr: int, *, bass: float = 0.0, brightness: float = 0.0,
         vocal: float = 0.0) -> np.ndarray:
    """UI sliders 0..1 -> +6 dB low shelf @100 Hz, +6 dB high shelf @8 kHz, +4 dB @2.5 kHz."""
    sections = []
    if bass > 0:
        sections.append(shelf(sr, 100.0, 6.0 * bass, "low"))
    if brightness > 0:
        sections.append(shelf(sr, 8000.0, 6.0 * brightness, "high"))
    if vocal > 0:
        sections.append(peaking(sr, 2500.0, 4.0 * vocal, 1.0))
    return apply_sos(x, np.concatenate(sections)) if sections else x


def split_bands(x: np.ndarray, sr: int, freq: float = 180.0) -> tuple[np.ndarray, np.ndarray]:
    """Linkwitz-Riley 4th order (two cascaded Butterworth-2): low + high sums back flat."""
    lo = butter(2, freq, "low", fs=sr, output="sos")
    hi = butter(2, freq, "high", fs=sr, output="sos")
    low = sosfilt(np.concatenate([lo, lo]), x, axis=0)
    high = sosfilt(np.concatenate([hi, hi]), x, axis=0)
    return low.astype(np.float32), high.astype(np.float32)


def pan(x: np.ndarray, position: float) -> np.ndarray:
    """Constant-power pan for stereo, position -1 (left) .. +1 (right)."""
    if not position or x.shape[1] != 2:
        return x
    angle = (np.clip(position, -1, 1) + 1) * np.pi / 4
    gains = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32) * np.sqrt(2)
    x = np.asarray(x, dtype=np.float32)
    x *= gains  # in place: the caller hands over its own copy
    return x


def wsola(x: np.ndarray, rate: float, *, frame: int = 2048, hop: int = 512,
          tolerance: int = 512) -> np.ndarray:
    """Waveform-similarity overlap-add time stretch. rate > 1 plays faster (shorter output),
    pitch unchanged. Good on drums and full mixes at the small ratios DJs use (<= 8%)."""
    if abs(rate - 1.0) < 1e-4 or x.shape[0] < frame * 2:
        return x.astype(np.float32)
    n, ch = x.shape
    window = np.hanning(frame).astype(np.float32)[:, None]
    hop_in = hop * rate
    n_out = int((n - frame - 2 * tolerance) / hop_in)
    if n_out < 2:
        return x.astype(np.float32)
    mono = x.mean(axis=1)
    pad = np.pad(mono, (tolerance, tolerance + frame))
    xp = np.pad(x, ((tolerance, tolerance + frame), (0, 0)))
    out = np.zeros((n_out * hop + frame, ch), dtype=np.float32)
    norm = np.zeros((n_out * hop + frame, 1), dtype=np.float32)
    dec = 4  # search on a 4x decimated signal, then refine on full rate
    prev = tolerance  # padded index of the previously used frame
    for k in range(n_out):
        nominal = round(k * hop_in) + tolerance
        if k == 0:
            best = nominal
        else:
            target = pad[prev + hop: prev + hop + frame]
            lo = nominal - tolerance
            seg = pad[lo: nominal + tolerance + frame]
            coarse = np.correlate(seg[::dec], target[::dec], mode="valid")
            c = int(np.argmax(coarse)) * dec
            r0, r1 = max(0, c - dec), min(2 * tolerance, c + dec)
            fine = np.correlate(seg[r0: r1 + frame], target, mode="valid")
            best = lo + r0 + int(np.argmax(fine))
        o = k * hop
        out[o: o + frame] += xp[best: best + frame] * window
        norm[o: o + frame] += window
        prev = best
    return (out / np.maximum(norm, 1e-3)).astype(np.float32)
