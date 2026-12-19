"""Build the conversion reference from a user's best voice segments.

Zero-shot converters (Seed-VC) clone from one short reference (they use up to ~25-30 s), so
*which* seconds we send matters. We pick the cleanest voiced stretches across all accepted
samples, join them with short crossfades and loudness-normalise the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from automix.audio.features import (
    ANALYSIS_SR,
    FRAME,
    HOP,
    frame_db,
    frame_signal,
    pitch_track,
    prepare,
)
from automix.audio.io import Audio, resample, to_mono
from automix.audio.levels import normalize

REFERENCE_SR = 44100
MAX_REFERENCE_S = 25.0
MIN_SEGMENT_S = 1.0
CROSSFADE_S = 0.03


@dataclass
class Segment:
    source: int  # index of the sample it came from
    start_s: float
    end_s: float
    score: float  # mean voicing strength x loudness weight

    @property
    def duration(self) -> float:
        return self.end_s - self.start_s


def voiced_segments(audio: Audio, source: int = 0, gap_s: float = 0.25) -> list[Segment]:
    """Contiguous voiced regions (short gaps bridged), each scored by voicing confidence."""
    x = prepare(audio)
    track = pitch_track(x)
    db = frame_db(frame_signal(x))
    voiced = track.voiced
    gap = int(gap_s / track.hop_s)
    # Bridge short unvoiced gaps (consonants, breaths) so phrases stay whole.
    filled = voiced.copy()
    idx = np.flatnonzero(voiced)
    for a, b in pairwise(idx):
        if 1 < b - a <= gap:
            filled[a:b] = True

    segments: list[Segment] = []
    start = None
    for i, v in enumerate(np.append(filled, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            s_t, e_t = start * track.hop_s, ((i - 1) * HOP + FRAME) / ANALYSIS_SR
            if e_t - s_t >= MIN_SEGMENT_S:
                strength = float(np.mean(track.voicing[start:i]))
                level = float(np.clip((np.mean(db[start:i]) + 50) / 40, 0, 1))
                segments.append(Segment(source, s_t, min(e_t, audio.duration),
                                        strength * (0.5 + 0.5 * level)))
            start = None
    return segments


def build_reference(samples: list[Audio], max_s: float = MAX_REFERENCE_S) -> tuple[Audio, float]:
    """Return (reference audio, voiced seconds used). Best segments first, time-ordered within
    a sample so the reference still sounds natural."""
    candidates = [seg for i, a in enumerate(samples) for seg in voiced_segments(a, i)]
    candidates.sort(key=lambda s: s.score, reverse=True)
    chosen: list[Segment] = []
    total = 0.0
    for seg in candidates:
        if total >= max_s:
            break
        take = min(seg.duration, max_s - total)
        if take < MIN_SEGMENT_S * 0.5:
            continue
        chosen.append(Segment(seg.source, seg.start_s, seg.start_s + take, seg.score))
        total += take
    chosen.sort(key=lambda s: (s.source, s.start_s))

    pieces = []
    for seg in chosen:
        src = resample(to_mono(samples[seg.source]), REFERENCE_SR).samples[:, 0]
        a, b = int(seg.start_s * REFERENCE_SR), int(seg.end_s * REFERENCE_SR)
        pieces.append(src[a:b])
    joined = _crossfade_join(pieces, int(CROSSFADE_S * REFERENCE_SR))
    reference = Audio(joined[:, None].astype(np.float32), REFERENCE_SR)
    return normalize(reference, target_lufs=-20.0, peak_ceiling_db=-1.0), round(total, 2)


def _crossfade_join(pieces: list[np.ndarray], fade: int) -> np.ndarray:
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    out = pieces[0].astype(np.float32)
    for piece in pieces[1:]:
        n = min(fade, out.size, piece.size)
        if n == 0:
            out = np.concatenate([out, piece])
            continue
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        overlap = out[-n:] * (1 - ramp) + piece[:n] * ramp
        out = np.concatenate([out[:-n], overlap, piece[n:]])
    return out
