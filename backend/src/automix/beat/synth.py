"""Small numpy instruments for rendering a voice sketch: drums, 808, bass, piano and pad.

Additive / subtractive synthesis with band-limited oscillators (harmonics stop below
Nyquist), so nothing aliases and no sample packs or SoundFonts need licensing or downloading.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, oaconvolve, sosfilt

SR = 44100
_rng = np.random.default_rng(7)  # fixed: the same sketch always renders the same audio


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def _filter(x: np.ndarray, kind: str, freq: float | tuple[float, float], order: int = 2):
    return sosfilt(butter(order, freq, kind, fs=SR, output="sos"), x)


def adsr(n: int, attack: float, decay: float, sustain: float, release: float,
         gate: float) -> np.ndarray:
    """Envelope for a note held `gate` seconds, total length n samples."""
    t = np.arange(n) / SR
    env = np.where(t < attack, t / max(attack, 1e-4),
                   sustain + (1 - sustain) * np.exp(-(t - attack) / max(decay, 1e-4)))
    held = np.where(t <= gate, env, 0.0)
    level_at_release = env[min(n - 1, int(gate * SR))] if n else 0.0
    tail = level_at_release * np.exp(-(t - gate) / max(release, 1e-4))
    return np.where(t <= gate, held, tail)


def saw(freq: float, seconds: float, *, harmonics: int = 24, detune_cents: float = 0.0,
        phase: float = 0.0) -> np.ndarray:
    t = _t(seconds)
    f = freq * 2 ** (detune_cents / 1200)
    out = np.zeros_like(t)
    for k in range(1, harmonics + 1):
        if k * f >= SR / 2 * 0.9:
            break
        out += np.sin(2 * np.pi * k * f * t + k * phase) / k
    return out * 0.55


# ── melodic voices ────────────────────────────────────────────────────────────────────────


def synth_bass(midi: float, gate: float) -> np.ndarray:
    n = int((gate + 0.15) * SR)
    f = midi_hz(midi)
    tone = saw(f, n / SR, harmonics=18) + 0.6 * np.sin(2 * np.pi * f * _t(n / SR))
    tone = _fit(_filter(tone, "lowpass", min(1400.0, f * 9), order=4), n)
    return np.tanh(1.6 * tone) * adsr(n, 0.005, 0.25, 0.6, 0.06, gate) * 0.7


def piano(midi: float, gate: float) -> np.ndarray:
    f = midi_hz(midi)
    length = gate + 1.2
    t = _t(length)
    out = np.zeros_like(t)
    for k in range(1, 8):
        fk = f * k * np.sqrt(1 + 0.0004 * k * k)  # slight string inharmonicity
        if fk >= SR / 2 * 0.9:
            break
        decay = 1.6 / (1 + 0.35 * k) * (440 / max(f, 60)) ** 0.3
        out += (1 / k ** 1.3) * np.sin(2 * np.pi * fk * t) * np.exp(-t / decay)
    hammer = _filter(_rng.standard_normal(len(t)), "bandpass", (1500, 5000)) * np.exp(-t / 0.004)
    env = np.minimum(1.0, t / 0.003) * np.where(t <= gate, 1.0, np.exp(-(t - gate) / 0.25))
    return (out * 0.45 + hammer * 0.05) * env


def pad(midi: float, gate: float) -> np.ndarray:
    n = int((gate + 0.8) * SR)
    f = midi_hz(midi)
    tone = sum(saw(f, n / SR, harmonics=12, detune_cents=c, phase=p)
               for c, p in ((-8, 0.0), (0, 1.3), (8, 2.1)))
    tone = _fit(_filter(tone, "lowpass", 2200.0, order=2), n)
    return tone * adsr(n, 0.35, 0.6, 0.75, 0.7, gate) * 0.28


def lead(midi: float, gate: float) -> np.ndarray:
    n = int((gate + 0.12) * SR)
    f = midi_hz(midi)
    t = _t(n / SR)
    vibrato = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3)
    phase = 2 * np.pi * np.cumsum(f * vibrato) / SR
    tone = sum(np.sin(k * phase) / k for k in range(1, 8) if k * f < SR / 2 * 0.9)
    tone = _fit(_filter(tone, "lowpass", 3500.0), n)
    return tone * adsr(n, 0.01, 0.2, 0.7, 0.08, gate) * 0.35


VOICES = {"synth": synth_bass, "piano": piano, "ambient": pad, "lead": lead}


# ── drums ─────────────────────────────────────────────────────────────────────────────────


def kick(punch: float = 1.0) -> np.ndarray:
    t = _t(0.45)
    freq = 45 + 90 * np.exp(-t / 0.035)
    body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / 0.18)
    click = _filter(_rng.standard_normal(len(t)), "highpass", 2000) * np.exp(-t / 0.003)
    return np.tanh(1.5 * (body + 0.15 * click * punch)) * 0.9


def bass_808(midi: float, gate: float) -> np.ndarray:
    length = max(0.35, gate + 0.25)
    t = _t(length)
    f = midi_hz(midi)
    glide = f * (1 + 0.6 * np.exp(-t / 0.02))
    body = np.sin(2 * np.pi * np.cumsum(glide) / SR)
    env = np.minimum(1, t / 0.002) * np.exp(-t / max(0.35, gate * 0.9))
    return np.tanh(2.2 * body * env) * 0.8


def snare(tone_hz: float = 190.0, decay: float = 0.16) -> np.ndarray:
    t = _t(0.35)
    noise = _filter(_rng.standard_normal(len(t)), "bandpass", (1200, 9000)) * np.exp(-t / decay)
    body = np.sin(2 * np.pi * tone_hz * t) * np.exp(-t / 0.06)
    return (0.55 * noise + 0.5 * body) * 0.8


def clap() -> np.ndarray:
    t = _t(0.3)
    noise = _filter(_rng.standard_normal(len(t)), "bandpass", (900, 6000))
    env = sum(np.where(t >= d, np.exp(-(t - d) / 0.012), 0.0) for d in (0.0, 0.011, 0.022))
    env = env + 0.6 * np.where(t >= 0.03, np.exp(-(t - 0.03) / 0.09), 0.0)
    return noise * env * 0.45


def hat(open_: bool = False) -> np.ndarray:
    t = _t(0.4 if open_ else 0.08)
    noise = _filter(_rng.standard_normal(len(t)), "highpass", 7000, order=4)
    return noise * np.exp(-t / (0.12 if open_ else 0.018)) * 0.32


def crackle(seconds: float) -> np.ndarray:
    """Vinyl crackle for lo-fi: sparse clicks over faint hiss (a looped second of noise)."""
    n = int(seconds * SR)
    out = np.resize(_filter(_rng.standard_normal(SR), "bandpass", (2000, 8000)) * 0.004, n)
    click = _filter(_rng.standard_normal(64), "highpass", 1500) * np.exp(-np.arange(64) / 8)
    for at in _rng.integers(0, max(1, n - 64), int(seconds * 6)):
        out[at:at + 64] += click * _rng.uniform(-0.05, 0.05)
    return out


# ── space ─────────────────────────────────────────────────────────────────────────────────


def reverb(x: np.ndarray, seconds: float = 1.6, wet: float = 0.25) -> np.ndarray:
    """Convolution with decaying stereo noise: a cheap, smooth room."""
    t = _t(seconds)
    ir = _rng.standard_normal((len(t), 2)) * np.exp(-t / (seconds / 5))[:, None]
    ir = np.stack([_filter(ir[:, c], "lowpass", 6000) for c in range(2)], 1)
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True))
    mono = (x.mean(axis=1) if x.ndim == 2 else x).astype(np.float32)
    tail = np.stack([oaconvolve(mono, ir[:, c].astype(np.float32))[: len(mono)]
                     for c in range(2)], 1)
    dry = x if x.ndim == 2 else np.stack([x, x], 1)
    return dry * (1 - wet) + tail * wet
