"""Music orchestration: prompt building -> provider routing -> storage.

Pipelines
- generate: prompt (+ optional lyrics) -> caption/metadata -> music provider -> file
- song:     prompt -> LLM lyrics -> caption/metadata -> music provider -> file
"""

from __future__ import annotations

import re
from collections.abc import Callable

from automix.ai.gateway import LLMGateway
from automix.ai.prompt_guard import PromptGuard
from automix.jobs import JobContext
from automix.lyrics.schemas import LyricsRequest
from automix.lyrics.service import LyricsService
from automix.music.prompt_builder import build_music_request
from automix.music.router import MusicRouter
from automix.music.schemas import AudioFormat, GenerateParams, GenerateResult, SongParams
from automix.storage import FileService


class MusicService:
    def __init__(
        self,
        router: MusicRouter,
        files: FileService,
        gateway: LLMGateway | None,
        lyrics: LyricsService | None,
        output_url: Callable[[str], str],
        audio_format: AudioFormat = "wav",
        guard: PromptGuard | None = None,
    ):
        self.router = router
        self.files = files
        self.gateway = gateway
        self.lyrics = lyrics
        self.output_url = output_url
        self.audio_format = audio_format
        self.guard = guard

    def generate(self, params: GenerateParams, ctx: JobContext, *, progress_offset: float = 0.0,
                 title: str | None = None) -> GenerateResult:
        span = 1.0 - progress_offset

        def progress(fraction: float, stage: str) -> None:
            ctx.progress(progress_offset + span * fraction, stage)

        progress(0.02, "preparing prompt")
        request = build_music_request(params, gateway=self.gateway,
                                      audio_format=self.audio_format, guard=self.guard)
        progress(0.1, "submitting")
        result = self.router.generate(request, progress)
        progress(0.95, "saving")
        stored = self.files.save_audio(result.audio, ext=result.ext, kind="output",
                                       filename=f"automix_{_slug(title)}.{result.ext}")
        return GenerateResult(
            output_file_id=stored.id,
            output_url=self.output_url(stored.id),
            prompt=params.prompt,
            caption=request.caption,
            lyrics=request.lyrics,
            duration=stored.duration_s or result.duration or request.duration,
            bpm=result.bpm,
            key=result.key_scale,
            seed=result.seed,
            provider=result.provider,
            model=result.model,
            title=title,
            **({"message": "The live GPU is busy, so this is the closest beat from the AutoMix "
                           "beat bank."} if result.extra.get("closest_match") else {}),
        )

    def song(self, params: SongParams, ctx: JobContext) -> GenerateResult:
        if self.lyrics is None:
            raise RuntimeError("Lyrics service is required for the song pipeline.")
        ctx.progress(0.02, "writing lyrics")
        structure = "short" if params.duration <= 75 else "standard"
        written = self.lyrics.generate(LyricsRequest(
            prompt=params.prompt, genre=params.genre, mood=params.mood,
            language=params.language, bpm=params.bpm, structure=structure))
        ctx.progress(0.2, "lyrics ready")
        music_prompt = f"{params.mood} {params.genre} song, {params.prompt}"[:500]
        return self.generate(
            GenerateParams(prompt=music_prompt, lyrics=written.lyrics, duration=params.duration,
                           bpm=params.bpm, instrumental=False,
                           vocal_language=params.vocal_language, seed=params.seed),
            ctx, progress_offset=0.2, title=written.title)


def _slug(title: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (title or "track").lower()).strip("_")[:60] or "track"
