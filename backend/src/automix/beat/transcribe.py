"""Voice sketch -> musical events (F06).

A hum or whistle becomes notes (pitch track -> segmentation -> tuning correction -> grid ->
key fit); a beatbox becomes drum hits (onsets -> kick / snare / hat by spectrum). Everything
is quantised to a 16-step-per-bar grid at the tempo the user performed, which the arranger
then plays back at the tempo the user asked for.

Pure numpy: no basic-pitch / torch, so it runs on the free API server in well under a second.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.ndimage import median_filter

from automix.analysis.tonal import MAJOR, MINOR, NOTES
from automix.audio.features import ANALYSIS_SR, FRAME, frame_db, frame_signal, pitch_track

STEPS_PER_BAR = 16
MIN_NOTE_S = 0.07
SPLIT_SEMITONES = 0.8
ATTACK_DB = 6.0  # a jump this large inside a voiced run is a re-articulated note
MAX_BARS = 8

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)


@dataclass
class Note:
    start_s: float
    dur_s: float
    pitch: float  # fractional MIDI as sung
    midi: int = 0  # after tuning correction and key fit
    step: int = 0  # 16th-note grid position
    steps: int = 1  # length in 16ths
    velocity: int = 96


@dataclass
class Hit:
    start_s: float
    kind: str  # "kick" | "snare" | "hat"
    strength: float = 1.0
    step: int = 0


@dataclass
class Sketch:
    """What the user performed, on a grid."""

    kind: str  # "melodic" | "percussive"
    performed_bpm: float
    bars: int
    notes: list[Note] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    tonic: int = 9  # pitch class (A)
    mode: str = "minor"
    voiced_ratio: float = 0.0

    @property
    def key_name(self) -> str:
        return f"{NOTES[self.tonic]} {self.mode}"

    @property
    def scale(self) -> tuple[int, ...]:
        return MAJOR_SCALE if self.mode == "major" else MINOR_SCALE


# ── input type ────────────────────────────────────────────────────────────────────────────


def voiced_ratio(x: np.ndarray, sr: int = ANALYSIS_SR) -> float:
    """Share of the audible frames that have a clear pitch (hum ~0.6+, beatbox ~0.1)."""
    track = pitch_track(x, sr)
    loud = frame_db(frame_signal(x)) > -45.0
    n = min(len(loud), len(track.f0))
    audible = loud[:n].sum()
    return float((track.voiced[:n] & loud[:n]).sum() / audible) if audible else 0.0


# ── melody ────────────────────────────────────────────────────────────────────────────────


def segment_notes(x: np.ndarray, sr: int = ANALYSIS_SR) -> list[Note]:
    """Pitch track -> notes. Splits on unvoiced gaps, pitch jumps and fresh attacks."""
    track = pitch_track(x, sr)
    hop = track.hop_s
    midi = np.full(track.f0.shape, np.nan)
    voiced = track.voiced
    midi[voiced] = 69 + 12 * np.log2(track.f0[voiced] / 440.0)
    smooth = midi.copy()
    if voiced.any():
        filled = np.where(voiced, midi, np.nanmedian(midi))
        smooth = np.where(voiced, median_filter(filled, size=5, mode="nearest"), np.nan)
    # 20 ms energy frames centred like the pitch frames, to catch re-sung (repeated) notes
    short = np.concatenate([x[FRAME // 2 - 160:], np.zeros(FRAME, x.dtype)])
    db = frame_db(frame_signal(short, 320, 160))[: len(smooth)]
    if len(db) < len(smooth):
        db = np.pad(db, (0, len(smooth) - len(db)), constant_values=-120.0)

    notes: list[Note] = []
    start = None
    values: list[float] = []

    def close(end: int) -> None:
        if start is not None and (end - start) * hop >= MIN_NOTE_S:
            notes.append(Note(start * hop, (end - start) * hop, float(np.median(values))))

    for i, m in enumerate(smooth):
        if np.isnan(m):
            close(i)
            start, values = None, []
            continue
        attack = i >= 4 and db[i] - db[i - 4:i].min() > ATTACK_DB
        if start is not None and (abs(m - np.median(values)) > SPLIT_SEMITONES or
                                  (attack and (i - start) * hop >= MIN_NOTE_S)):
            close(i)
            start, values = None, []
        if start is None:
            start = i
        values.append(m)
    close(len(smooth))
    return notes


def tuning_offset(pitches: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Global detune in semitones (-0.5..0.5): people rarely hum at A=440."""
    if len(pitches) == 0:
        return 0.0
    angles = 2 * np.pi * (pitches - np.round(pitches))
    w = np.ones_like(pitches) if weights is None else weights
    return float(np.angle(np.sum(w * np.exp(1j * angles))) / (2 * np.pi))


def estimate_key(pcs: np.ndarray, weights: np.ndarray) -> tuple[int, str]:
    """Krumhansl-Kessler correlation on a duration-weighted pitch-class histogram."""
    hist = np.bincount(pcs % 12, weights=weights, minlength=12)
    if hist.sum() == 0:
        return 9, "minor"
    best = (-2.0, 9, "minor")
    for mode, profile in (("major", MAJOR), ("minor", MINOR)):
        for tonic in range(12):
            r = np.corrcoef(hist, np.roll(profile, tonic))[0, 1]
            if np.isfinite(r) and r > best[0]:
                best = (r, tonic, mode)
    return best[1], best[2]


def snap_to_scale(midi: int, tonic: int, scale: tuple[int, ...], raw: float) -> int:
    """Move an out-of-key note to the nearest scale tone (ties go towards what was sung)."""
    if (midi - tonic) % 12 in scale:
        return midi
    candidates = [m for m in (midi - 1, midi + 1) if (m - tonic) % 12 in scale]
    return min(candidates, key=lambda m: abs(m - raw))


# ── percussion ────────────────────────────────────────────────────────────────────────────


def detect_hits(x: np.ndarray, sr: int = ANALYSIS_SR) -> list[Hit]:
    """Onsets by band-wise spectral flux, each classified kick / snare / hat by its spectrum.

    Flux is taken over ~24 log-spaced bands, so a kick's falling pitch (which moves energy
    between FFT bins inside one band) does not read as a second hit.
    """
    n_fft, hop = 512, 128
    x = np.concatenate([np.zeros(n_fft, x.dtype), x])  # lets a hit at t=0 register
    frames = frame_signal(x, n_fft, hop) * np.hanning(n_fft)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    edges = np.unique(np.geomspace(1, len(freqs) - 1, 25).astype(int))
    csum = np.concatenate([np.zeros((len(mag), 1)), np.cumsum(mag, axis=1)], 1)
    bands = (csum[:, edges[1:]] - csum[:, edges[:-1]]) / np.maximum(1, np.diff(edges))
    logb = np.log1p(10 * bands)
    band_flux = np.maximum(0, np.diff(logb, axis=0, prepend=logb[:1]))
    # each band against its own loudest change: quiet hats count as much as loud kicks
    flux = (band_flux / np.maximum(band_flux.max(axis=0, keepdims=True), 1e-9)).mean(axis=1)
    if flux.max() <= 0:
        return []
    flux = flux / flux.max()
    loud = frame_db(frames) > -45.0
    local = median_filter(flux, size=int(0.3 * sr / hop) | 1, mode="nearest")
    thresh = np.maximum(0.15, local + 0.1)
    min_gap = int(0.09 * sr / hop)
    hits: list[Hit] = []
    last = -min_gap
    for i in range(1, len(flux) - 1):
        if not (flux[i] >= thresh[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]):
            continue
        if i - last < min_gap or not loud[min(i + 2, len(loud) - 1)]:
            continue
        last = i
        span = mag[i:i + 5].sum(axis=0)
        total = span.sum() + 1e-9
        centroid = float((span * freqs).sum() / total)
        low = float(span[freqs < 250].sum() / total)
        high = float(span[freqs > 4000].sum() / total)
        if low > 0.35 or centroid < 900:
            kind = "kick"
        elif high > 0.35 or centroid > 3500:
            kind = "hat"
        else:
            kind = "snare"
        # frame i spans samples [i*hop, i*hop + n_fft) of the padded signal; the hit begins
        # around the frame's end, which is i*hop in the original signal
        hits.append(Hit(max(0.0, i * hop / sr), kind, float(flux[i])))
    return hits


# ── grid ──────────────────────────────────────────────────────────────────────────────────


def fit_tempo(onsets: np.ndarray, target_bpm: float) -> float:
    """The performed tempo whose 16th grid best fits the onsets, preferring the target.

    Humans rarely keep the exact requested tempo; finding the grid they actually used keeps
    the rhythm, and the arranger then re-times it to the requested BPM.
    """
    if len(onsets) < 3:
        return float(target_bpm)
    rel = onsets - onsets[0]
    best, best_score = float(target_bpm), np.inf
    for bpm in np.arange(50.0, 200.5, 0.5):
        sixteenth = 60.0 / bpm / 4
        pos = rel / sixteenth
        err = float(np.mean(np.abs(pos - np.round(pos))))
        steps = np.round(pos)
        collisions = 1 - len(np.unique(steps)) / len(steps)
        score = err + 0.6 * collisions + 0.12 * abs(np.log2(bpm / target_bpm))
        if score < best_score:
            best, best_score = float(bpm), score
    return best


def snap_bars(total_steps: int) -> int:
    bars = max(1, int(np.ceil(total_steps / STEPS_PER_BAR)))
    for b in (1, 2, 4, 8):
        if bars <= b:
            return b
    return MAX_BARS


# ── entry point ───────────────────────────────────────────────────────────────────────────


def transcribe(x: np.ndarray, target_bpm: float, *, force: str | None = None,
               sr: int = ANALYSIS_SR) -> Sketch:
    """x: mono at ANALYSIS_SR. force: "melodic" / "percussive" to skip auto-detection."""
    ratio = voiced_ratio(x, sr)
    kind = force or ("melodic" if ratio >= 0.35 else "percussive")
    if kind == "melodic":
        return _melodic(x, target_bpm, ratio, sr)
    return _percussive(x, target_bpm, ratio, sr)


def _melodic(x: np.ndarray, target_bpm: float, ratio: float, sr: int) -> Sketch:
    notes = segment_notes(x, sr)
    if not notes:
        return Sketch("melodic", float(target_bpm), 1, voiced_ratio=ratio)
    raw = np.array([n.pitch for n in notes])
    durs = np.array([n.dur_s for n in notes])
    offset = tuning_offset(raw, durs)
    rounded = np.round(raw - offset).astype(int)
    tonic, mode = estimate_key(rounded, durs)
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE

    bpm = fit_tempo(np.array([n.start_s for n in notes]), target_bpm)
    sixteenth = 60.0 / bpm / 4
    t0 = notes[0].start_s
    placed: dict[int, Note] = {}
    for note, midi, pitch in zip(notes, rounded, raw - offset, strict=True):
        note.midi = snap_to_scale(int(midi), tonic, scale, float(pitch))
        note.step = round((note.start_s - t0) / sixteenth)
        note.steps = max(1, round(note.dur_s / sixteenth))
        if note.step not in placed or note.dur_s > placed[note.step].dur_s:
            placed[note.step] = note
    ordered = [placed[s] for s in sorted(placed)]
    for a, b in pairwise(ordered):  # no overlaps on a monophonic line
        a.steps = max(1, min(a.steps, b.step - a.step))
    bars = snap_bars(ordered[-1].step + ordered[-1].steps)
    kept = [n for n in ordered if n.step < bars * STEPS_PER_BAR]
    for n in kept:
        n.steps = min(n.steps, bars * STEPS_PER_BAR - n.step)
    return Sketch("melodic", bpm, bars, notes=kept, tonic=tonic, mode=mode, voiced_ratio=ratio)


def _percussive(x: np.ndarray, target_bpm: float, ratio: float, sr: int) -> Sketch:
    hits = detect_hits(x, sr)
    if not hits:
        return Sketch("percussive", float(target_bpm), 1, voiced_ratio=ratio)
    bpm = fit_tempo(np.array([h.start_s for h in hits]), target_bpm)
    sixteenth = 60.0 / bpm / 4
    t0 = hits[0].start_s
    seen: set[tuple[int, str]] = set()
    placed: list[Hit] = []
    for h in hits:
        h.step = round((h.start_s - t0) / sixteenth)
        if (h.step, h.kind) not in seen:
            seen.add((h.step, h.kind))
            placed.append(h)
    bars = snap_bars(placed[-1].step + 1)
    placed = [h for h in placed if h.step < bars * STEPS_PER_BAR]
    return Sketch("percussive", bpm, bars, hits=placed, voiced_ratio=ratio)
