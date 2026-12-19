"""Frame-level features: energy and pitch (shared by voice quality, auto-key and voice-to-beat).

Pitch uses batched normalised autocorrelation (the core idea of YIN/ACF trackers) with
parabolic peak interpolation: accurate to a few cents on clean voice, fully vectorised in
numpy, no numba/librosa needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from automix.audio.io import Audio, resample, to_mono

ANALYSIS_SR = 16000
FRAME = 1024  # 64 ms at 16 kHz: two periods of 31 Hz, plenty for voice (>= 70 Hz)
HOP = 160  # 10 ms
F0_MIN, F0_MAX = 70.0, 1000.0
VOICING_THRESHOLD = 0.6
PEAK_RATIO = 0.85


def prepare(audio: Audio) -> np.ndarray:
    """Mono float32 at ANALYSIS_SR."""
    return resample(to_mono(audio), ANALYSIS_SR).samples[:, 0]


def frame_signal(x: np.ndarray, frame: int = FRAME, hop: int = HOP) -> np.ndarray:
    if x.size < frame:
        x = np.pad(x, (0, frame - x.size))
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def frame_db(frames: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


@dataclass
class PitchTrack:
    f0: np.ndarray  # Hz per frame, NaN where unvoiced
    voicing: np.ndarray  # 0..1 periodicity strength per frame
    hop_s: float

    @property
    def voiced(self) -> np.ndarray:
        return ~np.isnan(self.f0)

    def median_f0(self) -> float | None:
        voiced = self.f0[self.voiced]
        return float(np.median(voiced)) if voiced.size >= 10 else None


def pitch_track(x: np.ndarray, sr: int = ANALYSIS_SR, *, silence_db: float = -50.0,
                threshold: float = VOICING_THRESHOLD) -> PitchTrack:
    frames = frame_signal(x)
    frames = frames - frames.mean(axis=1, keepdims=True)
    loud = frame_db(frames) > silence_db
    window = np.hanning(FRAME).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, n=2 * FRAME, axis=1)
    acf = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :FRAME]
    # Correct for the window's own autocorrelation so long lags aren't penalised.
    w_acf = np.fft.irfft(np.abs(np.fft.rfft(window, n=2 * FRAME)) ** 2)[:FRAME]
    acf = acf / np.maximum(w_acf, 1e-9)[None, :]
    acf = acf / np.maximum(acf[:, :1], 1e-12)

    lo, hi = int(sr / F0_MAX), min(int(sr / F0_MIN), FRAME - 2)
    region = acf[:, lo - 1:hi + 1]
    centre = region[:, 1:-1]
    # A periodic signal's ACF peaks at every multiple of its period, so the global maximum can
    # land on 2x/3x the period (an octave-down error). Like YIN, take the FIRST local maximum
    # that is nearly as strong as the best one.
    is_peak = (centre >= region[:, :-2]) & (centre >= region[:, 2:])
    best = np.max(np.where(is_peak, centre, -np.inf), axis=1, keepdims=True)
    candidate = is_peak & (centre >= PEAK_RATIO * best)
    has_peak = candidate.any(axis=1)
    lag = np.argmax(candidate, axis=1) + lo
    rows = np.arange(len(lag))
    peak = np.where(has_peak, acf[rows, lag], 0.0)

    # Parabolic interpolation around the peak for sub-sample lag precision.
    left, right = acf[rows, lag - 1], acf[rows, lag + 1]
    denom = left - 2 * peak + right
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / denom, 0.0)
    true_lag = lag + np.clip(np.nan_to_num(shift), -1, 1)

    voicing = np.clip(peak, 0, 1)
    voiced = loud & (voicing >= threshold)
    f0 = np.where(voiced, sr / true_lag, np.nan)
    return PitchTrack(f0=f0.astype(np.float64), voicing=voicing, hop_s=HOP / sr)


def hz_to_midi(hz: float) -> float:
    return 69 + 12 * np.log2(hz / 440.0)
