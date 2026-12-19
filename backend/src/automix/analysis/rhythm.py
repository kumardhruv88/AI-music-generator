"""Tempo, beats and downbeats with numpy/scipy only (no librosa, no models), light enough for a
free 0.1-CPU server.

Method (classic MIR, after Ellis 2007 "Beat Tracking by Dynamic Programming"):
1. Onset strength: half-wave rectified spectral flux of log-compressed band energies.
2. Tempo: autocorrelation of the onset envelope weighted by a log-normal tempo prior
   (centre 120 BPM, one-octave spread), refined by parabolic interpolation.
3. Beats: dynamic programming that trades onset strength against deviation from the period.
4. Downbeats (4/4): the beat phase whose low-band (kick/bass) onsets are strongest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve

SR = 22050
N_FFT = 1024
HOP = 256
FPS = SR / HOP  # ~86 frames per second
BANDS = 48
MIN_BPM, MAX_BPM = 60.0, 200.0
PRIOR_BPM, PRIOR_OCTAVES = 120.0, 1.0
TIGHTNESS = 100.0


@dataclass
class Onsets:
    strength: np.ndarray  # full band, normalised
    low: np.ndarray  # < 150 Hz (kick / bass), normalised


@dataclass
class Rhythm:
    bpm: float
    bpm_confidence: float
    bpm_alternative: float  # the half/double-time reading (DJs often disagree on these)
    beat_times: list[float]
    downbeat_times: list[float]
    onset_rate: float  # onsets per second, for the energy estimate


def _band_edges(n_bins: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    edges_hz = np.geomspace(40.0, SR / 2, BANDS + 1)
    return np.searchsorted(freqs, edges_hz).clip(1, n_bins)


def onset_strength(x: np.ndarray) -> Onsets:
    """x: mono float signal at SR."""
    if x.size < N_FFT:
        x = np.pad(x, (0, N_FFT - x.size))
    window = np.hanning(N_FFT).astype(np.float32)
    n_frames = 1 + (x.size - N_FFT) // HOP
    edges = _band_edges(N_FFT // 2 + 1)
    low_bin = int(np.searchsorted(np.fft.rfftfreq(N_FFT, 1 / SR), 150.0))
    bands = np.empty((n_frames, BANDS), dtype=np.float32)
    low = np.empty(n_frames, dtype=np.float32)
    chunk = 2048  # frames per block keeps memory flat on long tracks
    for start in range(0, n_frames, chunk):
        idx = np.arange(start, min(n_frames, start + chunk))
        frames = x[idx[:, None] * HOP + np.arange(N_FFT)] * window
        mag = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
        csum = np.concatenate([np.zeros((len(idx), 1), np.float32), np.cumsum(mag, axis=1)], 1)
        bands[idx] = (csum[:, edges[1:]] - csum[:, edges[:-1]]) / np.maximum(
            1, edges[1:] - edges[:-1])
        low[idx] = mag[:, 1:low_bin].sum(axis=1)
    logb = np.log1p(1000.0 * bands)
    flux = np.maximum(0.0, np.diff(logb, axis=0, prepend=logb[:1])).mean(axis=1)
    loglow = np.log1p(1000.0 * low)
    low_flux = np.maximum(0.0, np.diff(loglow, prepend=loglow[:1]))
    return Onsets(_normalise(flux), _normalise(low_flux))


def _normalise(env: np.ndarray) -> np.ndarray:
    env = env - uniform_filter1d(env, size=int(FPS), mode="nearest")  # remove slow trend
    env = np.maximum(env, 0.0)
    scale = env.std()
    return (env / scale).astype(np.float32) if scale > 1e-9 else env.astype(np.float32)


def estimate_tempo(env: np.ndarray) -> tuple[float, float]:
    """Returns (bpm, confidence 0..1)."""
    if env.size < FPS * 2 or not env.any():
        return 0.0, 0.0
    centred = env - env.mean()
    ac = fftconvolve(centred, centred[::-1], mode="full")[centred.size - 1:]
    ac = ac / (ac[0] + 1e-9)
    min_lag, max_lag = int(FPS * 60 / MAX_BPM), int(FPS * 60 / MIN_BPM) + 1
    lags = np.arange(min_lag, min(max_lag, ac.size - 1))
    if lags.size < 3:
        return 0.0, 0.0
    bpms = 60.0 * FPS / lags
    prior = np.exp(-0.5 * (np.log2(bpms / PRIOR_BPM) / PRIOR_OCTAVES) ** 2)
    score = np.maximum(ac[lags], 0.0) * prior
    i = int(np.argmax(score))
    lag = float(lags[i])
    if 0 < i < lags.size - 1:  # parabolic refinement between lags
        a, b, c = score[i - 1], score[i], score[i + 1]
        denom = a - 2 * b + c
        if denom < 0:
            lag += 0.5 * (a - c) / denom
    second = np.partition(score, -2)[-2] if score.size > 1 else 0.0
    peaks = score[(score > np.roll(score, 1)) & (score >= np.roll(score, -1))]
    rival = np.sort(peaks)[-2] if peaks.size > 1 else second
    confidence = float(np.clip((score[i] - rival) / (score[i] + 1e-9), 0.0, 1.0))
    return 60.0 * FPS / lag, confidence


def track_beats(env: np.ndarray, bpm: float) -> np.ndarray:
    """Dynamic-programming beat tracker. Returns beat frame indices."""
    if bpm <= 0 or not env.any():
        return np.array([], dtype=int)
    period = 60.0 * FPS / bpm
    width = max(1, round(period / 32))
    gauss = np.exp(-0.5 * (np.arange(-width * 4, width * 4 + 1) / width) ** 2)
    local = np.convolve(env, gauss, mode="same")
    offsets = np.arange(-round(2 * period), -round(period / 2) + 1)
    penalty = -TIGHTNESS * np.log(-offsets / period) ** 2
    n = local.size
    cum = local.astype(np.float64).copy()
    back = np.full(n, -1, dtype=np.int64)
    first = True
    for i in range(n):
        prev = i + offsets
        ok = prev >= 0
        if not ok.any():
            continue
        cand = cum[prev[ok]] + penalty[ok]
        j = int(np.argmax(cand))
        if first and local[i] < 0.01 * local.max():
            continue  # don't start the chain on silence
        first = False
        cum[i] = local[i] + cand[j]
        back[i] = prev[ok][j]
    # last beat: the latest strong local maximum of the cumulative score
    is_max = (cum > np.roll(cum, 1)) & (cum >= np.roll(cum, -1))
    maxima = np.flatnonzero(is_max)
    if maxima.size == 0:
        return np.array([], dtype=int)
    strong = maxima[cum[maxima] >= 0.5 * np.median(cum[maxima])]
    tail = strong[strong >= n - 2 * period] if strong.size else maxima
    beat = int(tail[np.argmax(cum[tail])] if tail.size else strong[-1])
    beats = []
    while beat >= 0:
        beats.append(beat)
        beat = int(back[beat])
    beats = np.array(beats[::-1], dtype=int)
    return _trim(beats, local)


def _trim(beats: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Drop weak beats at the edges (fade-ins/outs, silence)."""
    if beats.size == 0:
        return beats
    strength = local[beats]
    threshold = 0.5 * np.sqrt(np.mean(strength ** 2))
    keep = np.flatnonzero(strength >= threshold)
    return beats[keep[0]: keep[-1] + 1] if keep.size else beats


def downbeat_phase(beats: np.ndarray, low: np.ndarray, meter: int = 4) -> int:
    if beats.size < meter * 2:
        return 0
    width = 3
    padded = np.pad(low, width)
    strength = np.array([padded[b: b + 2 * width + 1].max() for b in beats])
    scores = [strength[p::meter].mean() for p in range(meter)]
    return int(np.argmax(scores))


def analyse_rhythm(x: np.ndarray) -> Rhythm:
    onsets = onset_strength(x)
    bpm, confidence = estimate_tempo(onsets.strength)
    beats = track_beats(onsets.strength, bpm)
    times = beats / FPS
    if beats.size >= 4:
        # Least-squares slope of beat time vs beat index: averages out the ~11.6 ms frame
        # quantisation that a median inter-beat interval would keep.
        slope = np.polyfit(np.arange(times.size), times, 1)[0]
        bpm = float(60.0 / slope)
    phase = downbeat_phase(beats, onsets.low)
    peaks = (onsets.strength > np.roll(onsets.strength, 1)) & (
        onsets.strength >= np.roll(onsets.strength, -1)) & (onsets.strength > 1.0)
    duration = x.size / SR
    return Rhythm(
        bpm=round(bpm, 2), bpm_confidence=round(confidence, 3),
        bpm_alternative=round(bpm / 2 if bpm >= 120 else bpm * 2, 2) if bpm else 0.0,
        beat_times=[round(float(t), 3) for t in times],
        downbeat_times=[round(float(t), 3) for t in times[phase::4]],
        onset_rate=round(float(peaks.sum() / max(duration, 1e-6)), 3))
