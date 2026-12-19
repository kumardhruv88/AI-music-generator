"""Voice sample quality gate.

Bad references are the #1 cause of bad voice clones (noise, clipping, music in the background,
too little actual voice), so every sample is measured before it can shape a user's voice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from automix.audio.features import frame_db, frame_signal, pitch_track, prepare
from automix.audio.io import Audio
from automix.audio.levels import peak_db

Verdict = Literal["pass", "warn", "fail"]

MIN_SECONDS, GOOD_SECONDS, MAX_SECONDS = 5.0, 10.0, 180.0
SILENCE_DB = -50.0
# Calibrated on synthetic voice + white noise (fail ~ SNR < 4 dB, warn ~ SNR < 10 dB). Re-check
# against real phone recordings once the beta collects some (docs/features/F12).
FAIL_CLARITY_DB, WARN_CLARITY_DB = 8.0, 15.0


@dataclass
class QualityReport:
    verdict: Verdict
    score: int  # 0..100, used to rank samples for the reference
    duration_s: float
    voiced_s: float
    clarity_db: float  # harmonic-to-noise ratio of the voiced frames
    clipping_pct: float
    silence_pct: float
    peak_db: float
    median_f0_hz: float | None
    issues: list[str] = field(default_factory=list)  # human-readable, shown in the UI

    def to_dict(self) -> dict:
        return asdict(self)


def analyse(audio: Audio) -> QualityReport:
    x = prepare(audio)
    frames = frame_signal(x)
    db = frame_db(frames)
    loud = db > SILENCE_DB
    track = pitch_track(x)
    hop_s = track.hop_s

    duration = audio.duration
    voiced_s = float(track.voiced.sum() * hop_s)
    silence_pct = float(100 * (1 - loud.mean())) if db.size else 100.0
    active = db[loud] if loud.any() else db
    clarity = harmonic_to_noise_db(track.voicing[track.voiced])
    clipping = float(100 * np.mean(np.abs(audio.samples) >= 0.999))
    peak = peak_db(audio)

    issues: list[str] = []
    fail = False
    warn = False
    if duration < MIN_SECONDS:
        issues.append(f"Too short: record at least {MIN_SECONDS:.0f} seconds.")
        fail = True
    elif duration > MAX_SECONDS:
        issues.append(f"Too long: keep each take under {MAX_SECONDS / 60:.0f} minutes.")
        fail = True
    if voiced_s < 3.0:
        issues.append("We can barely hear a voice. Sing or speak closer to the microphone.")
        fail = True
    elif voiced_s < GOOD_SECONDS * 0.5:
        issues.append("Little voiced audio. Longer, continuous singing works best.")
        warn = True
    if clipping > 1.0:
        issues.append("The recording is distorted (clipping). Move back or lower the input gain.")
        fail = True
    elif clipping > 0.1:
        issues.append("Slight clipping detected. Lower the input gain a little.")
        warn = True
    if clarity < FAIL_CLARITY_DB:
        issues.append("Too much background noise. Record somewhere quieter.")
        fail = True
    elif clarity < WARN_CLARITY_DB:
        issues.append("Some background noise. A quieter room will improve your voice.")
        warn = True
    if peak < -30 and active.size:
        issues.append("Very quiet recording. Move closer to the microphone.")
        warn = True
    if silence_pct > 60:
        issues.append("Lots of silence. Trim the pauses or keep singing.")
        warn = True

    score = _score(voiced_s, clarity, clipping, silence_pct)
    verdict: Verdict = "fail" if fail else ("warn" if warn else "pass")
    return QualityReport(
        verdict=verdict, score=score, duration_s=round(duration, 2),
        voiced_s=round(voiced_s, 2), clarity_db=round(clarity, 1),
        clipping_pct=round(clipping, 3), silence_pct=round(silence_pct, 1),
        peak_db=round(peak, 1), median_f0_hz=_round(track.median_f0()), issues=issues,
    )


def harmonic_to_noise_db(voicing: np.ndarray) -> float:
    """HNR from normalised-autocorrelation peaks (Boersma 1993): 10*log10(r / (1 - r)).

    Background noise or music lowers periodicity, so this measures how clean the voice is,
    and works whether or not the take has pauses (a loud/quiet energy ratio does not).
    """
    if voicing.size == 0:
        return 0.0
    r = np.clip(np.median(voicing), 1e-6, 1 - 1e-4)
    return float(min(40.0, 10 * np.log10(r / (1 - r))))


def _score(voiced_s: float, clarity: float, clipping: float, silence_pct: float) -> int:
    s = (
        40 * min(1.0, voiced_s / 20.0)
        + 35 * float(np.clip((clarity - FAIL_CLARITY_DB) / 20, 0, 1))
        + 15 * float(np.clip(1 - clipping / 1.0, 0, 1))
        + 10 * float(np.clip(1 - silence_pct / 100, 0, 1))
    )
    return round(s)


def _round(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None
