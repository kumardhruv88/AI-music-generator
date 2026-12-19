"""Voice Studio pipelines (background jobs).

cover (F10):      section of the user's song -> stems (cached) -> render
voice_song (F11): prompt -> lyrics -> AI song (ACE-Step) -> stems -> render
render:           the agent converts the vocal into the user's voice (scores, retries) ->
                  mixed back on the original music -> saved with a Render row for learning.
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
from automix.music.schemas import SongParams
from automix.music.service import MusicService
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


class VoiceSongParams(SongParams):
    """Job type "voice_song": our own AI song, sung in the user's voice. Kept short (F11)."""

    voice_id: str = Field(min_length=1, max_length=32)
    duration: float = Field(default=30, ge=15, le=60)


class RenderStems(BaseModel):
    vocals_original: str
    vocals_converted: str
    music: str


class RenderResult(BaseModel):
    render_id: str
    output_file_id: str
    output_url: str
    duration: float
    similarity: float | None
    arm: str
    attempts: int
    settings: dict
    pitch_shift: int
    stems: RenderStems
    provider: str
    model: str


class CoverResult(RenderResult):
    song: SongMeta | None = None


class VoiceSongResult(RenderResult):
    title: str | None = None
    lyrics: str
    original_file_id: str  # the generated song with its original AI vocal, for A/B


class StudioService:
    def __init__(self, db: Database, files: FileService, voices: VoiceService,
                 separation: SeparationService, agent: VoiceAgent, *,
                 output_url: Callable[[str], str], audio_format: str = "mp3",
                 music: MusicService | None = None, max_cover_s: float = MAX_COVER_S):
        self.db = db
        self.max_cover_s = max_cover_s
        self.files = files
        self.voices = voices
        self.separation = separation
        self.agent = agent
        self.output_url = output_url
        self.audio_format = audio_format
        self.music = music

    # ── submit-time checks (fail fast with 404/409/422/503, not inside the job) ──
    def check_cover(self, params: CoverParams, client_id: str | None) -> None:
        self.voices.require_ready(params.voice_id, client_id)
        record = self._owned_file(params.source_file_id, client_id)
        self._require_engines("AI covers")
        duration = record.duration_s or 0.0
        if duration and params.start_s >= duration:
            raise AppError("The section starts after the end of the song.",
                           code="INVALID_PARAMS", status_code=422)
        end = min(params.end_s or duration, duration) if duration else params.end_s
        if end is None and not duration:
            end = params.start_s + self.max_cover_s
        if end is None or end - params.start_s > self.max_cover_s + 0.5:
            limit = (f"{self.max_cover_s / 60:.0f} minutes" if self.max_cover_s >= 120
                     else f"{self.max_cover_s:.0f} seconds")
            raise AppError(f"Pick a section of at most {limit}.", code="INVALID_PARAMS",
                           status_code=422)

    def _owned_file(self, file_id: str, client_id: str | None):
        record = self.files.get(file_id)
        if record.kind != "upload" or record.client_id != client_id:
            raise NotFound(f"File '{file_id}' not found.", code="FILE_NOT_FOUND")
        return record

    def _require_engines(self, what: str) -> None:
        if not self.separation.available or self.agent.converter is None:
            raise AppError(f"{what} need the separation and voice engines, which are not "
                           "configured on this server.", code="PROVIDER_NOT_CONFIGURED",
                           status_code=503)

    def check_voice_song(self, params: VoiceSongParams, client_id: str | None) -> None:
        self.voices.require_ready(params.voice_id, client_id)
        self._require_engines("Songs in your voice")
        if self.music is None or not self.music.router.providers:
            raise AppError("Music generation is not configured on this server.",
                           code="PROVIDER_NOT_CONFIGURED", status_code=503)

    # ── jobs ────────────────────────────────────────────────────────────────
    def cover(self, params: CoverParams, ctx: JobContext) -> CoverResult:
        self.check_cover(params, ctx.client_id)
        profile = self.voices.require_ready(params.voice_id, ctx.client_id)
        ctx.progress(0.02, "loading song")
        stems = self.separation.separate(
            params.source_file_id, start_s=params.start_s, end_s=params.end_s,
            progress=_span(ctx, 0.05, 0.35))
        title = params.song.title if params.song else "cover"
        mix = MixSettings(vocal_gain_db=params.vocal_gain_db, music_gain_db=params.music_gain_db,
                          fade_in_s=params.fade_in_s, fade_out_s=params.fade_out_s)
        r = self._render("cover", profile, stems, params.pitch_shift, mix, title, ctx, 0.37)
        return CoverResult(**r, song=params.song)

    def voice_song(self, params: VoiceSongParams, ctx: JobContext) -> VoiceSongResult:
        self.check_voice_song(params, ctx.client_id)
        profile = self.voices.require_ready(params.voice_id, ctx.client_id)
        song = self.music.song(SongParams(**params.model_dump(exclude={"voice_id"})),
                               _ScaledContext(ctx, 0.0, 0.4))
        stems = self.separation.separate(song.output_file_id, progress=_span(ctx, 0.4, 0.55))
        r = self._render("voice_song", profile, stems, "auto", MixSettings(fade_out_s=1.5),
                         song.title or "my song", ctx, 0.56)
        return VoiceSongResult(**r, title=song.title, lyrics=song.lyrics,
                               original_file_id=song.output_file_id)

    def _render(self, kind: str, profile, stems, pitch_shift, mix: MixSettings, title: str,
                ctx: JobContext, start: float) -> dict:
        """Shared tail: convert the vocal stem with the agent, mix on the music, save, log."""
        vocal = self.separation.load(stems, ("vocals",))
        music = self.separation.load(stems, ACCOMPANIMENT)
        ctx.progress(start, "analysing vocal range")
        shift = pitch_shift
        if shift == "auto":
            shift = octave_shift(profile.stats.get("median_f0_hz"), _median_f0(vocal))

        reference = self.files.read_bytes(self.files.get(profile.reference_file_id))
        outcome = self.agent.convert(profile.id, encode(vocal, "flac"), reference,
                                     semitone_shift=int(shift),
                                     progress=_span(ctx, start + 0.03, 0.85))
        converted = decode(outcome.result.audio)

        ctx.progress(0.88, "mixing")
        mixed = mix_cover(converted, music, mix, original_vocal=vocal)

        ctx.progress(0.94, "saving")
        name, fmt, owner = _slug(title), self.audio_format, ctx.client_id
        out = self.files.save_audio(encode(mixed, fmt), ext=fmt, kind="output",
                                    filename=f"{name}_my_voice.{fmt}", client_id=owner)
        vocal_file = self.files.save_audio(encode(converted, "flac"), ext="flac", kind="output",
                                           filename=f"{name}_my_vocal.flac", client_id=owner)
        music_file = self.files.save_audio(encode(music, "flac"), ext="flac", kind="output",
                                           filename=f"{name}_music.flac", client_id=owner)

        settings = {**asdict(outcome.settings), "pitch_shift": int(shift)}
        render = Render(profile_id=profile.id, kind=kind, job_id=ctx.job_id, arm=outcome.arm,
                        settings=settings, similarity=outcome.similarity,
                        attempts=len(outcome.attempts), output_file_id=out.id,
                        reference_version=profile.reference_version)
        with self.db.session() as s:
            s.add(render)
            s.flush()
            render_id = render.id
        return dict(
            render_id=render_id, output_file_id=out.id, output_url=self.output_url(out.id),
            duration=round(mixed.duration, 3), similarity=outcome.similarity, arm=outcome.arm,
            attempts=len(outcome.attempts), settings=settings, pitch_shift=int(shift),
            stems=RenderStems(vocals_original=stems.files["vocals"],
                              vocals_converted=vocal_file.id, music=music_file.id),
            provider=outcome.result.provider, model=outcome.result.model)


class _ScaledContext:
    """Lets a sub-pipeline report 0..1 progress into a slice of the parent job's bar."""

    def __init__(self, ctx: JobContext, lo: float, hi: float):
        self.job_id, self.client_id = ctx.job_id, ctx.client_id
        self.progress = _span(ctx, lo, hi)


def _span(ctx: JobContext, lo: float, hi: float) -> Callable[[float, str], None]:
    return lambda p, stage: ctx.progress(lo + (hi - lo) * max(0.0, min(1.0, p)), stage)


def _median_f0(vocal: Audio) -> float | None:
    return pitch_track(prepare(vocal)).median_f0()


def _slug(text: str) -> str:
    cleaned = "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")
    return "_".join(filter(None, cleaned.split("_")))[:60] or "cover"
