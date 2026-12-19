"""Track analysis (F02): tempo, beat grid, downbeats, key/Camelot, loudness and energy.

Pure DSP so it runs on the free API server; results are cached by the file's SHA-256 and the
analyser version, so re-analysing the same audio (even re-uploaded) is instant.
"""

from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy import select

from automix.analysis.rhythm import SR, analyse_rhythm
from automix.analysis.tonal import detect_key, energy_label
from automix.audio.io import decode, resample, to_mono
from automix.audio.levels import lufs
from automix.db import Database
from automix.models import Analysis
from automix.storage import FileService

ANALYZER_VERSION = "dsp-1"


class AnalysisService:
    def __init__(self, db: Database, files: FileService):
        self.db = db
        self.files = files

    def analyze(self, file_id: str) -> dict[str, Any]:
        record = self.files.get(file_id)
        data = self.files.read_bytes(record)
        sha = record.sha256 or hashlib.sha256(data).hexdigest()
        with self.db.session() as s:
            hit = s.scalars(select(Analysis).where(
                Analysis.sha256 == sha, Analysis.version == ANALYZER_VERSION)).first()
            if hit is not None:
                return {**hit.result, "file_id": file_id, "cached": True}

        audio = decode(data)
        mono = resample(to_mono(audio), SR).samples[:, 0]
        rhythm = analyse_rhythm(mono)
        key = detect_key(mono)
        loudness = lufs(audio)
        energy, energy_score = energy_label(loudness, rhythm.onset_rate)
        result: dict[str, Any] = {
            "bpm": rhythm.bpm,
            "bpm_confidence": rhythm.bpm_confidence,
            "bpm_alternative": rhythm.bpm_alternative,
            "beat_times": rhythm.beat_times,
            "downbeat_times": rhythm.downbeat_times,
            "duration": round(audio.duration, 3),
            "sample_rate": audio.sr,
            "key": key.name if key else None,
            "camelot": key.camelot if key else None,
            "key_confidence": key.confidence if key else 0.0,
            "loudness_lufs": round(loudness, 2),
            "energy": energy,
            "energy_score": energy_score,
            "analyzer_version": ANALYZER_VERSION,
            "message": "Analysis complete.",
        }
        with self.db.session() as s:
            s.add(Analysis(sha256=sha, version=ANALYZER_VERSION, result=result))
        return {**result, "file_id": file_id, "cached": False}
