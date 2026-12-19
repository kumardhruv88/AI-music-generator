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
# SNR thresholds (dB). Fail is unusable for cloning; warn is usable but will sound noisier.
FAIL_SNR_DB, WARN_SNR_DB = 5.0, 15.0


@dataclass
class QualityReport:
    verdict: Verdict
    score: int  # 0..100, used to rank samples for the reference
    duration_s: float
    voiced_s: float
    snr_db: float  # estimated signal-to-noise ratio (see estimate_snr_db)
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
    snr = estimate_snr_db(db, track.voicing[track.voiced])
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
    if snr < FAIL_SNR_DB:
        issues.append("Too much background noise. Record somewhere quieter.")
        fail = True
    elif snr < WARN_SNR_DB:
        issues.append("Some background noise. A quieter room will improve your voice.")
        warn = True
    if peak < -30 and active.size:
        issues.append("Very quiet recording. Move closer to the microphone.")
        warn = True
    if silence_pct > 60:
        issues.append("Lots of silence. Trim the pauses or keep singing.")
        warn = True

    score = _score(voiced_s, snr, clipping, silence_pct)
    verdict: Verdict = "fail" if fail else ("warn" if warn else "pass")
    return QualityReport(
        verdict=verdict, score=score, duration_s=round(duration, 2),
        voiced_s=round(voiced_s, 2), snr_db=round(snr, 1),
        clipping_pct=round(clipping, 3), silence_pct=round(silence_pct, 1),
        peak_db=round(peak, 1), median_f0_hz=_round(track.median_f0()), issues=issues,
    )


def estimate_snr_db(frame_levels_db: np.ndarray, voicing: np.ndarray) -> float:
    """SNR estimate that works for both speech and continuous singing.

    Two estimators, each blind where the other sees:
    - Level range (90th - 10th percentile frame level): pauses reveal the noise floor. Great
      for speech (~SNR + 6 dB), useless for an unbroken sung note (no pauses, range ~0).
    - Harmonic-to-noise ratio (Boersma 1993: 10*log10(r / (1 - r)) from autocorrelation peaks):
      noise lowers periodicity. Great for sustained notes (~SNR + 4 dB), but clean speech
      scores only ~7 dB because consonants are aperiodic.
    Taking the larger corrected estimate tracks true SNR within a few dB for both (measured on
    Windows-TTS speech and synthetic vibrato voice with white noise at 0-30 dB SNR).
    """
    level_est = 0.0
    if frame_levels_db.size:
        level_range = np.percentile(frame_levels_db, 90) - np.percentile(frame_levels_db, 10)
        level_est = float(level_range) - 6.0
    hnr_est = 0.0
    if voicing.size:
        r = float(np.clip(np.median(voicing), 1e-6, 1 - 1e-4))
        hnr_est = 10 * np.log10(r / (1 - r)) - 4.0
    return float(np.clip(max(level_est, hnr_est), 0.0, 60.0))


def _score(voiced_s: float, snr: float, clipping: float, silence_pct: float) -> int:
    s = (
        40 * min(1.0, voiced_s / 20.0)
        + 35 * float(np.clip((snr - FAIL_SNR_DB) / 25, 0, 1))
        + 15 * float(np.clip(1 - clipping / 1.0, 0, 1))
        + 10 * float(np.clip(1 - silence_pct / 100, 0, 1))
    )
    return round(s)


def _round(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None
