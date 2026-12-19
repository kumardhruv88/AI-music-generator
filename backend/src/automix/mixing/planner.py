"""DJ transition planner (F03): a pure function from two analyses to a MixPlan.

Rules (what a club DJ does):
- Track A keeps its tempo. Only B's overlap is time-stretched, and only when the ratio is within
  8%; otherwise try B at half/double time (70 <-> 140) before giving up on beat-matching.
- Transitions are whole bars (1, 2, 4, 8, 16, 32), close to the requested crossfade length.
- A is left on a phrase boundary (a downbeat that starts an 8-bar block) before its outro;
  B comes in on its first downbeat, so B's intro plays under A's last phrase.
- Keys are checked on the Camelot wheel; a clash keeps the overlap short.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

MAX_STRETCH = 0.08
BAR_OPTIONS = (1, 2, 4, 8, 16, 32)
PHRASE_BARS = 8
OUTRO_FRACTION = 0.92  # don't start the transition in the last 8% of A


@dataclass
class TrackInfo:
    bpm: float
    duration: float
    downbeats: list[float]
    beats: list[float]
    camelot: str | None = None

    @classmethod
    def from_analysis(cls, a: dict[str, Any]) -> TrackInfo:
        return cls(bpm=float(a.get("bpm") or 0.0), duration=float(a["duration"]),
                   downbeats=list(a.get("downbeat_times") or []),
                   beats=list(a.get("beat_times") or []), camelot=a.get("camelot"))


@dataclass
class MixPlan:
    target_bpm: float
    stretch_ratio: float  # B playback speed during the overlap (1.02 = 2% faster)
    beatmatched: bool
    bars: int
    transition_s: float
    a_exit_s: float  # where the overlap starts in A (A's timeline)
    b_entry_s: float  # where B starts playing (B's timeline)
    b_overlap_src_s: float  # seconds of original B consumed by the overlap
    key_compatible: bool | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def camelot_compatible(a: str | None, b: str | None) -> bool | None:
    """Same code, +-1 on the wheel with the same letter, or the relative major/minor."""
    pa, pb = _parse(a), _parse(b)
    if pa is None or pb is None:
        return None
    (na, la), (nb, lb) = pa, pb
    if la == lb:
        return min((na - nb) % 12, (nb - na) % 12) <= 1
    return na == nb


def _parse(code: str | None) -> tuple[int, str] | None:
    m = re.fullmatch(r"(1[0-2]|[1-9])([AB])", (code or "").strip().upper())
    return (int(m.group(1)), m.group(2)) if m else None


def fold_tempo(bpm_a: float, bpm_b: float) -> tuple[float, bool]:
    """B's playback ratio to match A, trying B at x1, x2 and x0.5."""
    if bpm_a <= 0 or bpm_b <= 0:
        return 1.0, False
    best = min((bpm_a / (bpm_b * m) for m in (1.0, 2.0, 0.5)), key=lambda r: abs(r - 1.0))
    return (best, True) if abs(best - 1.0) <= MAX_STRETCH else (1.0, False)


def snap_bars(crossfade_s: float, bpm: float) -> int:
    bar_s = 240.0 / bpm
    wanted = max(1.0, crossfade_s / bar_s)
    return min(BAR_OPTIONS, key=lambda b: (abs(b - wanted), b))


def plan_mix(a: TrackInfo, b: TrackInfo, crossfade_s: float) -> MixPlan:
    warnings: list[str] = []
    ratio, matched = fold_tempo(a.bpm, b.bpm)
    if not matched:
        warnings.append("Tempos are too far apart to beat-match; using a smooth crossfade.")
    tempo = a.bpm if a.bpm > 0 else 120.0
    bars = snap_bars(crossfade_s, tempo) if matched else 0
    key_ok = camelot_compatible(a.camelot, b.camelot)
    if key_ok is False and bars > 4:
        bars = 4
        warnings.append("Keys clash on the Camelot wheel; transition shortened to 4 bars.")

    transition_s = bars * 240.0 / tempo if matched else max(0.5, min(15.0, crossfade_s))
    # Never overlap more than half of either track.
    transition_s = min(transition_s, a.duration / 2, b.duration / 2)
    if matched and bars:
        bars = max(1, min(bars, int(transition_s * tempo / 240.0)))
        transition_s = bars * 240.0 / tempo

    latest = min(a.duration * OUTRO_FRACTION, a.duration) - transition_s
    a_exit = _exit_point(a.downbeats, latest) if matched else None
    if a_exit is None:
        a_exit = max(0.0, a.duration - transition_s)
    b_entry = b.downbeats[0] if matched and b.downbeats else 0.0
    b_src = transition_s * ratio
    if b_entry + b_src > b.duration:
        b_entry = max(0.0, b.duration - b_src)
    return MixPlan(target_bpm=round(tempo, 2), stretch_ratio=ratio, beatmatched=matched,
                   bars=bars, transition_s=transition_s, a_exit_s=a_exit, b_entry_s=b_entry,
                   b_overlap_src_s=b_src, key_compatible=key_ok, warnings=warnings)


def _exit_point(downbeats: list[float], latest: float) -> float | None:
    """Latest phrase-start downbeat (every 8th bar from the first) that fits; else the latest
    downbeat that fits."""
    fits = [(i, t) for i, t in enumerate(downbeats) if t <= latest]
    if not fits:
        return None
    phrases = [t for i, t in fits if i % PHRASE_BARS == 0 and i > 0]
    return phrases[-1] if phrases else fits[-1][1]
