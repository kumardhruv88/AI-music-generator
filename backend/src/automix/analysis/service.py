"""Track analysis (F02): tempo, beat grid, downbeats, key/Camelot, loudness and energy, plus
genre, mood, instruments and vocals from the ONNX audio tagger when it is available.

DSP plus a small CPU model, so it runs on the free API server; results are cached by the
file's SHA-256 and the analyser version, so re-analysing the same audio is instant.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from sqlalchemy import select

from automix.analysis.rhythm import SR, analyse_rhythm
from automix.analysis.tagger import SR as TAGGER_SR
from automix.analysis.tagger import AudioTagger
from automix.analysis.tonal import detect_key, energy_label
from automix.audio.io import decode, resample, to_mono
from automix.audio.levels import lufs
from automix.db import Database
from automix.models import Analysis
from automix.storage import FileService

ANALYZER_VERSION = "dsp-1"

log = logging.getLogger(__name__)


class AnalysisService:
    def __init__(self, db: Database, files: FileService, tagger: AudioTagger | None = None):
        self.db = db
        self.files = files
        self.tagger = tagger

    @property
    def version(self) -> str:
        """Cache key: enabling or changing the tagger re-analyses tracks once."""
        return f"{ANALYZER_VERSION}+{self.tagger.version}" if self.tagger else ANALYZER_VERSION

    def _tags(self, audio) -> dict[str, Any]:
        if self.tagger is None:
            return {}
        try:
            wave = resample(to_mono(audio), TAGGER_SR).samples[:, 0]
            return self.tagger.tag(wave).to_dict()
        except Exception:  # tagging is an extra: never fail the core analysis over it
            log.exception("audio tagging failed")
            return {}

    def analyze(self, file_id: str) -> dict[str, Any]:
        record = self.files.get(file_id)
        data = self.files.read_bytes(record)
        sha = record.sha256 or hashlib.sha256(data).hexdigest()
        with self.db.session() as s:
            hit = s.scalars(select(Analysis).where(
                Analysis.sha256 == sha, Analysis.version == self.version)).first()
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
            **self._tags(audio),
            "analyzer_version": self.version,
            "message": "Analysis complete.",
        }
        with self.db.session() as s:
            s.add(Analysis(sha256=sha, version=self.version, result=result))
        return {**result, "file_id": file_id, "cached": False}
