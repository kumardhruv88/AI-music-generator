"""Musical key (with Camelot code for harmonic mixing), loudness and energy.

Key: a chromagram (spectral energy folded into 12 pitch classes, 55 Hz - 2 kHz), median-filtered
over time to favour sustained harmonic notes over drum transients, then Pearson-correlated with
the 24 rotations of the Krumhansl-Kessler major/minor key profiles. Confidence is the margin
between the best and second-best key.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

SR = 22050
N_FFT = 4096
HOP = 2048
NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Key:
    tonic: str
    mode: str  # "major" | "minor"
    camelot: str
    confidence: float

    @property
    def name(self) -> str:
        return f"{self.tonic} {self.mode}"


def camelot(pc: int, mode: str) -> str:
    """C major = 8B, A minor = 8A; one step around the wheel = a fifth."""
    major_pc = pc if mode == "major" else (pc + 3) % 12
    number = (8 + 7 * major_pc) % 12 or 12
    return f"{number}{'B' if mode == 'major' else 'A'}"


def chromagram(x: np.ndarray) -> np.ndarray:
    """(frames, 12) pitch-class energy."""
    if x.size < N_FFT:
        x = np.pad(x, (0, N_FFT - x.size))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    band = (freqs >= 55.0) & (freqs <= 2000.0)
    pcs = (np.round(12 * np.log2(freqs[band] / 440.0)).astype(int) + 9) % 12
    fold = np.zeros((band.sum(), 12), dtype=np.float32)
    fold[np.arange(band.sum()), pcs] = 1.0
    window = np.hanning(N_FFT).astype(np.float32)
    n_frames = 1 + (x.size - N_FFT) // HOP
    out = np.empty((n_frames, 12), dtype=np.float32)
    for start in range(0, n_frames, 512):
        idx = np.arange(start, min(n_frames, start + 512))
        mag = np.abs(np.fft.rfft(x[idx[:, None] * HOP + np.arange(N_FFT)] * window, axis=1))
        out[idx] = np.sqrt(mag[:, band]) @ fold  # sqrt: compress loud partials
    return out


def detect_key(x: np.ndarray) -> Key | None:
    chroma = chromagram(x)
    if chroma.shape[0] >= 9:
        chroma = median_filter(chroma, size=(9, 1), mode="nearest")
    profile = chroma.sum(axis=0)
    if profile.sum() <= 1e-9 or np.ptp(profile) <= 1e-9 * profile.max():
        return None
    scores = []
    for mode, template in (("major", MAJOR), ("minor", MINOR)):
        for pc in range(12):
            scores.append((float(np.corrcoef(profile, np.roll(template, pc))[0, 1]), pc, mode))
    scores.sort(reverse=True)
    (best, pc, mode), (second, *_) = scores[0], scores[1]
    confidence = float(np.clip((best - second) / max(1e-6, 1 - second), 0.0, 1.0))
    return Key(NOTES[pc], mode, camelot(pc, mode), round(confidence, 3))


def energy_label(lufs: float, onset_rate: float) -> tuple[str, float]:
    """Heuristic 0..1 energy from loudness and rhythmic density, with low/medium/high bands."""
    loud = np.clip((lufs + 30.0) / 22.0, 0.0, 1.0)  # -30 LUFS -> 0, -8 LUFS -> 1
    busy = np.clip(onset_rate / 6.0, 0.0, 1.0)  # 6+ onsets/s is very busy
    score = float(0.6 * loud + 0.4 * busy)
    label = "high" if score >= 0.66 else "low" if score < 0.4 else "medium"
    return label, round(score, 3)
