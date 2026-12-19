"""On-server DSP for style transfer and remix: free, instant, and used whenever the GPU Spaces
are out of quota.

- song_grid          tempo, first downbeat, key and one chord per bar of a track
- build_backing      a genre arrangement (drums, bass, chords) that follows that grid
- place              overlay a rendered layer at a time offset (negative offsets crop)
- extract_vocals     "lite" centre-channel + harmonic mask vocal split (no model)
- duck / pump        sidechain-style gain curves
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import istft, stft

from automix.analysis import tonal
from automix.analysis.rhythm import SR as RHYTHM_SR
from automix.analysis.rhythm import analyse_rhythm
from automix.audio.io import Audio, conform, resample, to_mono
from automix.beat import synth
from automix.beat.arrange import STYLES, Arrangement, Event, triad
from automix.beat.transcribe import STEPS_PER_BAR

SR = synth.SR
_PREFERENCE = {"minor": (0, 5, 3, 4, 2, 6, 1), "major": (0, 4, 3, 5, 1, 2, 6)}


@dataclass
class Grid:
    bpm: float
    bpm_alternative: float
    start: float  # time of bar 0 (<= 0: the bar holding the first downbeat may start earlier)
    tonic: int
    mode: str
    degrees: list[int]  # chord (scale degree) per bar from `start`

    @property
    def bar_s(self) -> float:
        return 240.0 / self.bpm

    @property
    def first_downbeat(self) -> float:
        return self.start + self.bar_s if self.start < 0 else self.start

    @property
    def key_name(self) -> str:
        return f"{tonal.NOTES[self.tonic]} {self.mode}"


def stereo44(audio: Audio) -> Audio:
    return conform(audio, SR, 2)


def song_grid(mix: Audio, harmonic: Audio | None = None) -> Grid:
    """Beat grid from the full mix; key and chords from `harmonic` (an instrumental stem when
    one exists, so the vocal melody doesn't skew the harmony)."""
    mono = resample(to_mono(mix), RHYTHM_SR).samples[:, 0]
    rhythm = analyse_rhythm(mono)
    bpm = rhythm.bpm if rhythm.bpm and rhythm.bpm > 0 else 120.0
    bar_s = 240.0 / bpm
    marks = rhythm.downbeat_times or rhythm.beat_times or [0.0]
    first = float(marks[0])
    start = first - math.ceil(first / bar_s - 1e-6) * bar_s
    tone = mono if harmonic is None else resample(to_mono(harmonic), RHYTHM_SR).samples[:, 0]
    key = tonal.detect_key(tone)
    tonic, mode = (tonal.NOTES.index(key.tonic), key.mode) if key else (0, "major")
    bars = max(1, math.ceil((mix.duration - start) / bar_s))
    return Grid(bpm, rhythm.bpm_alternative, start, tonic, mode,
                estimate_chords(tone, tonic, mode, start, bar_s, bars))


def estimate_chords(x: np.ndarray, tonic: int, mode: str, start: float, bar_s: float,
                    bars: int) -> list[int]:
    """One diatonic triad per bar: the one whose notes hold most of the bar's chroma energy."""
    chroma = tonal.chromagram(x)
    times = (np.arange(len(chroma)) * tonal.HOP + tonal.N_FFT / 2) / tonal.SR
    degrees: list[int] = []
    for b in range(bars):
        lo, hi = start + b * bar_s, start + (b + 1) * bar_s
        rows = chroma[(times >= lo) & (times < hi)]
        profile = rows.sum(axis=0) if len(rows) else np.zeros(12)
        if profile.sum() <= 1e-6:
            degrees.append(degrees[-1] if degrees else 0)
            continue
        profile = profile / profile.sum()
        best, best_score = 0, -np.inf
        for rank, degree in enumerate(_PREFERENCE[mode]):
            pcs = triad(tonic, mode, degree)
            score = 1.25 * profile[pcs[0]] + profile[pcs[1]] + profile[pcs[2]] - 0.004 * rank
            if score > best_score:
                best, best_score = degree, score
        degrees.append(best)
    return degrees


def build_backing(grid: Grid, genre: str, instrument: str, bars: int, *, bpm: float | None = None,
                  drums: bool = True, bass: bool = True, chords: bool = True) -> Arrangement:
    """Genre drums, bass and chords following the song's chord per bar."""
    style = STYLES[genre]
    arr = Arrangement(bpm=bpm or grid.bpm, bars=bars, genre=genre, instrument=instrument,
                      tonic=grid.tonic, mode=grid.mode)
    rng = np.random.default_rng(5)

    def vel(base: int) -> int:
        return int(np.clip(base + rng.integers(-6, 7), 1, 127))

    for bar in range(bars):
        base = bar * STEPS_PER_BAR
        tri = triad(grid.tonic, grid.mode, grid.degrees[bar % len(grid.degrees)])
        arr.chord_roots.append(tri[0])
        if chords:
            root_m = 60 + tri[0] - (12 if tri[0] > 6 else 0)
            for pc in tri:
                arr.chords.append(Event(base, STEPS_PER_BAR, root_m + (pc - tri[0]) % 12, 66))
        if bass:
            bass_midi = 33 + (tri[0] - 33) % 12
            for s in style.bass_steps:
                arr.bass.append(Event(base + s, 3 if style.bass == "808" else 2, bass_midi,
                                      vel(100)))
        if not drums:
            continue
        arr.drums.extend((base + s, "kick", vel(115)) for s in style.kick)
        arr.drums.extend((base + s, "snare", vel(105)) for s in style.snare)
        arr.drums.extend((base + s, "hat", vel(62)) for s in style.hats)
        arr.drums.extend((base + s, "open_hat", vel(68)) for s in style.open_hats)
        if style.clap:
            arr.drums.extend((base + s, "clap", vel(95)) for s in (4, 12))
    return arr


def place(bus: np.ndarray, layer: np.ndarray, at_s: float, gain: float = 1.0) -> None:
    """Add `layer` into `bus` starting at `at_s` seconds (negative: its head is cropped)."""
    at = round(at_s * SR)
    src = layer[max(0, -at):]
    at = max(0, at)
    n = min(len(src), len(bus) - at)
    if n > 0:
        bus[at:at + n] += src[:n] * gain


# ── vocals ───────────────────────────────────────────────────────────────────────────────


def extract_vocals(audio: Audio) -> tuple[Audio, Audio]:
    """Model-free vocal estimate: keep time-frequency cells that are centre-panned (vocals are
    almost always mixed dead centre), harmonic rather than percussive, and in the voice band.
    Returns (vocals, instrumental); the two sum back to the input."""
    audio = stereo44(audio)
    x = audio.samples.T.astype(np.float32)  # (2, frames)
    nper, hop = 2048, 512
    _, _, spec = stft(x, fs=SR, nperseg=nper, noverlap=nper - hop)  # (2, bins, frames)
    left, right = spec[0], spec[1]
    power = np.abs(left) ** 2 + np.abs(right) ** 2 + 1e-12
    centre = np.clip(2 * np.real(left * np.conj(right)) / power, 0.0, 1.0) ** 3
    mid = 0.5 * (left + right)
    mag = np.abs(mid)
    harm = median_filter(mag, size=(1, 15), mode="nearest")
    perc = median_filter(mag, size=(15, 1), mode="nearest")
    harmonic = harm ** 2 / (harm ** 2 + perc ** 2 + 1e-12)
    freqs = np.fft.rfftfreq(nper, 1 / SR)
    band = (np.clip((freqs - 120) / 120, 0, 1) * np.clip((9000 - freqs) / 3000, 0, 1))[:, None]
    mask = uniform_filter1d(centre * harmonic * band, 3, axis=1)
    _, vocal = istft(mid * mask, fs=SR, nperseg=nper, noverlap=nper - hop)
    vocal = vocal[: audio.frames]
    if len(vocal) < audio.frames:
        vocal = np.pad(vocal, (0, audio.frames - len(vocal)))
    vocals = np.repeat(vocal[:, None], 2, axis=1).astype(np.float32)
    return Audio(vocals, SR), Audio(audio.samples - vocals, SR)


def envelope(x: np.ndarray, seconds: float = 0.05) -> np.ndarray:
    mono = x.mean(axis=1) if x.ndim == 2 else x
    power = uniform_filter1d(mono.astype(np.float64) ** 2, max(1, int(seconds * SR)))
    return np.sqrt(np.maximum(power, 0.0))


def duck(music: np.ndarray, vocal: np.ndarray, depth_db: float = 2.0) -> np.ndarray:
    """Lower the music by up to `depth_db` while the vocal is singing (smooth, 50 ms)."""
    env = envelope(vocal)
    peak = np.percentile(env, 95) if env.size else 0.0
    if peak <= 1e-6:
        return music
    amount = uniform_filter1d(np.clip(env / peak, 0, 1), int(0.2 * SR))
    gain = 10 ** (-depth_db * amount / 20)
    return (music * gain[:, None]).astype(np.float32)


def pump(x: np.ndarray, bpm: float, start: float, depth: float = 0.5) -> np.ndarray:
    """French-house sidechain: dip on every beat and swell back (like a kick-keyed comp)."""
    t = np.arange(len(x)) / SR - start
    beat = 60.0 / bpm
    phase = np.mod(t, beat)
    gain = 1 - depth * np.exp(-phase / (beat * 0.22))
    return (x * gain[:, None]).astype(np.float32)
