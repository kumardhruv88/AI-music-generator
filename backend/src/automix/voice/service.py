"""Voice profiles: consent -> samples -> curated reference (F12 enrolment)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from automix.audio.io import decode, encode
from automix.db import Database
from automix.errors import AppError, InvalidParams, NotFound, ProviderError
from automix.models import VoiceProfile, VoiceSample, VoiceStatus, utcnow
from automix.storage import FileService
from automix.voice.consent import Transcriber, new_challenge, verify
from automix.voice.quality import QualityReport, analyse
from automix.voice.reference import build_reference

log = logging.getLogger(__name__)

MAX_SAMPLES = 20
MAX_CONSENT_ATTEMPTS = 5


class VoiceQualityRejected(AppError):
    status_code = 422
    code = "VOICE_QUALITY"

    def __init__(self, report: QualityReport):
        super().__init__(" ".join(report.issues) or "This take can't be used.",
                         extra={"quality": report.to_dict()})
        self.report = report


@dataclass
class VoiceSettings:
    consent_ttl_s: float = 900
    consent_min_ratio: float = 0.8
    ready_reference_s: float = 8.0
    max_duration_s: float = 180.0


class VoiceService:
    def __init__(self, db: Database, files: FileService, transcriber: Transcriber | None,
                 settings: VoiceSettings | None = None):
        self.db, self.files, self.transcriber = db, files, transcriber
        self.settings = settings or VoiceSettings()

    # ── profiles ────────────────────────────────────────────────────────────
    def create(self, client_id: str | None, name: str) -> VoiceProfile:
        name = " ".join(name.split())[:60]
        if not name:
            raise InvalidParams("Give your voice a name.")
        profile = VoiceProfile(client_id=client_id, name=name, status=VoiceStatus.PENDING_CONSENT,
                               challenge=new_challenge(self.settings.consent_ttl_s).to_dict(),
                               stats={}, policy={})
        with self.db.session() as s:
            s.add(profile)
        return profile

    def get(self, profile_id: str, client_id: str | None) -> VoiceProfile:
        """Owner-only: someone else's voice is indistinguishable from a missing one (404)."""
        with self.db.session() as s:
            profile = s.get(VoiceProfile, profile_id)
        if profile is None or profile.client_id != client_id:
            raise NotFound("Voice not found.", code="VOICE_NOT_FOUND")
        return profile

    def list(self, client_id: str | None) -> list[VoiceProfile]:
        with self.db.session() as s:
            return (s.query(VoiceProfile).filter_by(client_id=client_id)
                    .order_by(VoiceProfile.created_at.desc()).all())

    def samples(self, profile_id: str) -> list[VoiceSample]:
        with self.db.session() as s:
            return (s.query(VoiceSample).filter_by(profile_id=profile_id)
                    .order_by(VoiceSample.created_at).all())

    def delete(self, profile_id: str, client_id: str | None) -> None:
        """Right to erasure: removes the profile, every take and the reference."""
        profile = self.get(profile_id, client_id)
        file_ids = [smp.file_id for smp in self.samples(profile.id)]
        if profile.reference_file_id:
            file_ids.append(profile.reference_file_id)
        if profile.consent and profile.consent.get("file_id"):
            file_ids.append(profile.consent["file_id"])
        with self.db.session() as s:
            s.query(VoiceSample).filter_by(profile_id=profile.id).delete()
            s.delete(s.get(VoiceProfile, profile.id))
        for file_id in set(file_ids):
            self.files.delete(file_id)

    # ── consent ─────────────────────────────────────────────────────────────
    def renew_challenge(self, profile_id: str, client_id: str | None) -> VoiceProfile:
        profile = self.get(profile_id, client_id)
        if profile.status != VoiceStatus.PENDING_CONSENT:
            raise InvalidParams("Consent is already verified for this voice.")
        return self._update(profile.id,
                            challenge=new_challenge(self.settings.consent_ttl_s).to_dict())

    def submit_consent(self, profile_id: str, client_id: str | None, data: bytes,
                       filename: str) -> tuple[VoiceProfile, dict]:
        profile = self.get(profile_id, client_id)
        if profile.status != VoiceStatus.PENDING_CONSENT:
            raise InvalidParams("Consent is already verified for this voice.")
        challenge = dict(profile.challenge or {})
        if not challenge or datetime.fromisoformat(challenge["expires_at"]) < datetime.now(UTC):
            raise AppError("The consent phrase expired. Request a new one.",
                           code="CONSENT_EXPIRED", status_code=410)
        if challenge.get("attempts", 0) >= MAX_CONSENT_ATTEMPTS:
            raise AppError("Too many attempts. Request a new phrase.",
                           code="CONSENT_LOCKED", status_code=429)
        if self.transcriber is None:
            raise ProviderError("Speech recognition is not configured (set GROQ_API_KEY).",
                                code="PROVIDER_NOT_CONFIGURED", status_code=503)

        record, _ = self.files.save_upload(data, filename=filename, client_id=client_id,
                                           max_duration_s=60, kind="voice")
        transcript = self.transcriber.transcribe(self.files.read_bytes(record),
                                                 record.filename)
        check = verify(transcript, challenge["phrase"], challenge["codes"],
                       self.settings.consent_min_ratio)
        result = {"verified": check.ok, "ratio": check.ratio,
                  "missing_codes": check.missing_codes, "transcript": transcript}
        if not check.ok:
            challenge["attempts"] = challenge.get("attempts", 0) + 1
            self._update(profile.id, challenge=challenge)
            self.files.delete(record.id)
            log.info("consent rejected (ratio %.2f, missing %s)", check.ratio,
                     check.missing_codes)
            return self.get(profile.id, client_id), result

        consent = {"phrase": challenge["phrase"], "transcript": transcript,
                   "ratio": check.ratio, "file_id": record.id,
                   "verified_at": utcnow().isoformat(), "asr": self.transcriber.name}
        profile = self._update(profile.id, consent=consent, challenge=None,
                               status=VoiceStatus.COLLECTING)
        # The consent recording is real speech in the user's voice: use it as a first sample.
        self._attach(profile, record.id, kind="consent", reject_on_fail=False)
        return self.get(profile.id, client_id), result

    # ── samples and reference ───────────────────────────────────────────────
    def add_sample(self, profile_id: str, client_id: str | None, data: bytes,
                   filename: str) -> tuple[VoiceProfile, QualityReport]:
        profile = self.get(profile_id, client_id)
        if profile.status == VoiceStatus.PENDING_CONSENT:
            raise AppError("Record the consent phrase first.", code="CONSENT_REQUIRED",
                           status_code=403)
        if len(self.samples(profile.id)) >= MAX_SAMPLES:
            raise InvalidParams(f"A voice can have at most {MAX_SAMPLES} takes. Delete some first.")
        record, _ = self.files.save_upload(data, filename=filename, client_id=client_id,
                                           max_duration_s=self.settings.max_duration_s,
                                           kind="voice")
        report = self._attach(profile, record.id, kind="sample", reject_on_fail=True)
        return self.get(profile.id, client_id), report

    def _attach(self, profile: VoiceProfile, file_id: str, *, kind: str,
                reject_on_fail: bool) -> QualityReport:
        record = self.files.get(file_id)
        report = analyse(decode(self.files.read_bytes(record)))
        if report.verdict == "fail" and reject_on_fail:
            self.files.delete(file_id)
            raise VoiceQualityRejected(report)
        with self.db.session() as s:
            s.add(VoiceSample(profile_id=profile.id, file_id=file_id, kind=kind,
                              quality=report.to_dict()))
        self.rebuild_reference(profile.id)
        return report

    def rebuild_reference(self, profile_id: str) -> VoiceProfile:
        with self.db.session() as s:
            profile = s.get(VoiceProfile, profile_id)
        usable = [smp for smp in self.samples(profile_id) if smp.quality.get("verdict") != "fail"]
        audios = [decode(self.files.read_bytes(self.files.get(smp.file_id))) for smp in usable]
        reference, seconds = build_reference(audios) if audios else (None, 0.0)

        old_reference = profile.reference_file_id
        fields: dict = {"reference_seconds": seconds}
        if reference is not None and reference.frames:
            stored = self.files.save_audio(encode(reference, "wav"), ext="wav", kind="reference",
                                           filename=f"voice_{profile.id[:8]}_reference.wav",
                                           client_id=profile.client_id)
            f0s = [smp.quality.get("median_f0_hz") for smp in usable
                   if smp.quality.get("median_f0_hz")]
            fields.update(
                reference_file_id=stored.id,
                reference_version=profile.reference_version + 1,
                stats={**profile.stats, "samples": len(usable),
                       "median_f0_hz": round(sorted(f0s)[len(f0s) // 2], 1) if f0s else None},
            )
        if profile.status != VoiceStatus.PENDING_CONSENT:
            ready = seconds >= self.settings.ready_reference_s
            fields["status"] = VoiceStatus.READY if ready else VoiceStatus.COLLECTING
        updated = self._update(profile_id, **fields)
        if old_reference and old_reference != updated.reference_file_id:
            self.files.delete(old_reference)
        return updated

    def require_ready(self, profile_id: str, client_id: str | None) -> VoiceProfile:
        profile = self.get(profile_id, client_id)
        if profile.status != VoiceStatus.READY or not profile.reference_file_id:
            raise AppError(
                f"Your voice needs about {self.settings.ready_reference_s:.0f} seconds of clean "
                "singing or speech first. Add a take on the My Voice page.",
                code="VOICE_NOT_READY", status_code=409)
        return profile

    # ── internals ───────────────────────────────────────────────────────────
    def _update(self, profile_id: str, **fields) -> VoiceProfile:
        with self.db.session() as s:
            profile = s.get(VoiceProfile, profile_id)
            for key, value in fields.items():
                setattr(profile, key, value)
            profile.updated_at = utcnow()
        with self.db.session() as s:
            return s.get(VoiceProfile, profile_id)
