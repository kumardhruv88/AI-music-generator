"""Voice Studio pipelines: the AI cover (F10) as a background job.

cover: section of the user's song -> stems (cached) -> agent converts the vocal into the
user's voice (scores, retries) -> mixed back on the original music -> saved with a Render row.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from automix.audio.features import pitch_track, prepare
from automix.audio.io import Audio, decode, encode
from automix.audio.mix import MixSettings, mix_cover, octave_shift
from automix.db import Database
from automix.errors import AppError, NotFound
from automix.jobs import JobContext
from automix.models import Render
from automix.separation import ACCOMPANIMENT, SeparationService
from automix.storage import FileService
from automix.voice.agent import VoiceAgent
from automix.voice.service import VoiceService

MAX_COVER_S = 300.0


class SongMeta(BaseModel):
    title: str = Field(max_length=200)
    artist: str = Field(default="", max_length=200)
    cover_url: str | None = Field(default=None, max_length=500)


class CoverParams(BaseModel):
    """Job type "cover"."""

    source_file_id: str = Field(min_length=1, max_length=32)
    voice_id: str = Field(min_length=1, max_length=32)
    song: SongMeta | None = None
    start_s: float = Field(default=0.0, ge=0)
    end_s: float | None = Field(default=None, gt=0)
    # Only whole octaves keep the vocal in the music's key; "auto" picks one from the ranges.
    pitch_shift: Literal["auto", -12, 0, 12] = "auto"
    vocal_gain_db: float = Field(default=0.0, ge=-24, le=12)
    music_gain_db: float = Field(default=0.0, ge=-24, le=12)
    fade_in_s: float = Field(default=0.5, ge=0, le=10)
    fade_out_s: float = Field(default=2.0, ge=0, le=10)

    @model_validator(mode="after")
    def _section(self) -> CoverParams:
        if self.end_s is not None:
            if self.end_s <= self.start_s:
                raise ValueError("end_s must be after start_s")
            if self.end_s - self.start_s > MAX_COVER_S:
                raise ValueError(f"a cover section can be at most {MAX_COVER_S:.0f} s")
        return self


class CoverStems(BaseModel):
    vocals_original: str
    vocals_converted: str
    music: str


class CoverResult(BaseModel):
    render_id: str
    output_file_id: str
    output_url: str
    duration: float
    similarity: float | None
    arm: str
    attempts: int
    settings: dict
    pitch_shift: int
    stems: CoverStems
    song: SongMeta | None = None
    provider: str
    model: str


class StudioService:
    def __init__(self, db: Database, files: FileService, voices: VoiceService,
                 separation: SeparationService, agent: VoiceAgent, *,
                 output_url: Callable[[str], str], audio_format: str = "mp3"):
        self.db = db
        self.files = files
        self.voices = voices
        self.separation = separation
        self.agent = agent
        self.output_url = output_url
        self.audio_format = audio_format

    # ── submit-time checks (fail fast with 404/409/422/503, not inside the job) ──
    def check_cover(self, params: CoverParams, client_id: str | None) -> None:
        self.voices.require_ready(params.voice_id, client_id)
        record = self._owned_file(params.source_file_id, client_id)
        if not self.separation.available or self.agent.converter is None:
            raise AppError("AI covers need the separation and voice engines, which are not "
                           "configured on this server.", code="PROVIDER_NOT_CONFIGURED",
                           status_code=503)
        duration = record.duration_s or 0.0
        if duration and params.start_s >= duration:
            raise AppError("The section starts after the end of the song.",
                           code="INVALID_PARAMS", status_code=422)
        end = min(params.end_s or duration, duration) if duration else params.end_s
        if end is not None and end - params.start_s > MAX_COVER_S:
            raise AppError(f"Pick a section of at most {MAX_COVER_S / 60:.0f} minutes.",
                           code="INVALID_PARAMS", status_code=422)

    def _owned_file(self, file_id: str, client_id: str | None):
        record = self.files.get(file_id)
        if record.kind != "upload" or record.client_id != client_id:
            raise NotFound(f"File '{file_id}' not found.", code="FILE_NOT_FOUND")
        return record

    # ── the job ─────────────────────────────────────────────────────────────
    def cover(self, params: CoverParams, ctx: JobContext) -> CoverResult:
        self.check_cover(params, ctx.client_id)
        profile = self.voices.require_ready(params.voice_id, ctx.client_id)
        ctx.progress(0.02, "loading song")

        stems = self.separation.separate(
            params.source_file_id, start_s=params.start_s, end_s=params.end_s,
            progress=lambda p, s: ctx.progress(0.05 + 0.3 * p, s))
        vocal = self.separation.load(stems, ("vocals",))
        music = self.separation.load(stems, ACCOMPANIMENT)
        ctx.progress(0.37, "analysing vocal range")

        shift = params.pitch_shift
        if shift == "auto":
            shift = octave_shift(profile.stats.get("median_f0_hz"), _median_f0(vocal))

        reference = self.files.read_bytes(self.files.get(profile.reference_file_id))
        outcome = self.agent.convert(
            profile.id, encode(vocal, "flac"), reference, semitone_shift=int(shift),
            progress=lambda p, s: ctx.progress(0.4 + 0.45 * p, s))
        converted = decode(outcome.result.audio)

        ctx.progress(0.88, "mixing")
        mixed = mix_cover(converted, music, MixSettings(
            vocal_gain_db=params.vocal_gain_db, music_gain_db=params.music_gain_db,
            fade_in_s=params.fade_in_s, fade_out_s=params.fade_out_s), original_vocal=vocal)

        ctx.progress(0.94, "saving")
        title = _slug(params.song.title if params.song else "cover")
        save = self.files.save_audio
        out = save(encode(mixed, self.audio_format), ext=self.audio_format, kind="output",
                   filename=f"{title}_my_voice.{self.audio_format}", client_id=ctx.client_id)
        vocal_file = save(encode(converted, "flac"), ext="flac", kind="output",
                          filename=f"{title}_my_vocal.flac", client_id=ctx.client_id)
        music_file = save(encode(music, "flac"), ext="flac", kind="output",
                          filename=f"{title}_music.flac", client_id=ctx.client_id)

        settings = {**asdict(outcome.settings), "pitch_shift": int(shift)}
        render = Render(profile_id=profile.id, kind="cover", job_id=ctx.job_id, arm=outcome.arm,
                        settings=settings, similarity=outcome.similarity,
                        attempts=len(outcome.attempts), output_file_id=out.id,
                        reference_version=profile.reference_version)
        with self.db.session() as s:
            s.add(render)
            s.flush()
            render_id = render.id

        return CoverResult(
            render_id=render_id, output_file_id=out.id, output_url=self.output_url(out.id),
            duration=round(mixed.duration, 3), similarity=outcome.similarity, arm=outcome.arm,
            attempts=len(outcome.attempts), settings=settings, pitch_shift=int(shift),
            stems=CoverStems(vocals_original=stems.files["vocals"],
                             vocals_converted=vocal_file.id, music=music_file.id),
            song=params.song, provider=outcome.result.provider, model=outcome.result.model)


def _median_f0(vocal: Audio) -> float | None:
    return pitch_track(prepare(vocal)).median_f0()


def _slug(text: str) -> str:
    cleaned = "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")
    return "_".join(filter(None, cleaned.split("_")))[:60] or "cover"
