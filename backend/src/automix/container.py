"""Composition root: builds every service once at startup from settings.

Routes never construct services themselves; they read them from app.state.services. Tests
build a container with fake providers and hand it to create_app().
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

from automix.ai.gateway import LLMGateway
from automix.ai.metrics import AIMetrics
from automix.ai.prompt_guard import PromptGuard, build_prompt_guard
from automix.ai.providers import ChatProvider, build_providers
from automix.analysis.service import AnalysisService
from automix.analysis.tagger import AudioTagger
from automix.beat.service import VoiceToBeatParams, VoiceToBeatService
from automix.db import Database
from automix.fullsong import JioSaavnFullSong
from automix.jobs import JobService
from automix.lyrics.service import LyricsService
from automix.mixing.engine import MixParams, MixService
from automix.music.factory import build_music_providers
from automix.music.providers import MusicProvider
from automix.music.router import MusicRouter
from automix.music.schemas import GenerateParams, SongParams
from automix.music.service import MusicService
from automix.recognition import RapidShazam, RecognitionService, Recognizer, SpaceShazam
from automix.restyle.remix import RemixParams, RemixService
from automix.restyle.spaces import AceAudio2Audio, Restyler, SpaceVocalSplitter, VocalSplitter
from automix.restyle.style_transfer import StyleTransferParams, StyleTransferService
from automix.separation import (
    FalDemucsSeparator,
    HFSpaceSeparator,
    MockSeparator,
    SeparationService,
    Separator,
)
from automix.settings import Settings
from automix.songs import DeezerSearch, ITunesSearch, PreviewFetcher, SongSearchService
from automix.storage import FileService, LocalBlobStore
from automix.voice.agent import VoiceAgent
from automix.voice.consent import GroqWhisperTranscriber, Transcriber
from automix.voice.conversion import HFSpaceSeedVC, MockConverter, ModalSeedVC, VoiceConverter
from automix.voice.service import VoiceService, VoiceSettings
from automix.voice.studio import CoverParams, StudioService, VoiceSongParams

log = logging.getLogger(__name__)

_DEFAULT = object()  # sentinel: "build from settings" (None means "explicitly disabled")


@dataclass
class Services:
    settings: Settings
    db: Database
    files: FileService
    jobs: JobService
    metrics: AIMetrics
    gateway: LLMGateway
    lyrics: LyricsService
    router: MusicRouter
    music: MusicService
    guard: PromptGuard | None = None
    voices: VoiceService | None = None
    songs: SongSearchService | None = None
    separation: SeparationService | None = None
    converter: VoiceConverter | None = None
    agent: VoiceAgent | None = None
    studio: StudioService | None = None
    analysis: AnalysisService | None = None
    mixer: MixService | None = None
    recognition: RecognitionService | None = None
    voice_to_beat: VoiceToBeatService | None = None
    style_transfer: StyleTransferService | None = None
    remix: RemixService | None = None

    def start(self) -> None:
        self.db.create_all()
        recovered = self.jobs.recover_interrupted()
        if recovered:
            log.warning("marked %d interrupted job(s) as failed", recovered)
        log.info(
            "services ready",
            extra={"provider": ",".join(
                [p.name for p in self.gateway.providers] + [p.name for p in self.router.providers]
            )},
        )

    def close(self) -> None:
        self.jobs.shutdown()
        self.db.engine.dispose()


def build_tagger(settings: Settings) -> AudioTagger | None:
    """The ONNX tagger, when its model ships with the app (off by default in tests: speed)."""
    if settings.tagger_model == "none" or settings.env == "test":
        return None
    tagger = AudioTagger(settings.tagger_model)
    return tagger if tagger.available else None


def build_spaces(settings: Settings, transport: httpx.BaseTransport | None = None
                 ) -> tuple[Restyler | None, VocalSplitter | None]:
    """Audio-in ZeroGPU Spaces: only with an HF token (anonymous quota is too small) and never
    in tests."""
    if settings.env == "test" or not settings.hf_token:
        return None, None
    token = settings.hf_token.get_secret_value()
    restyler = (AceAudio2Audio(token, settings.hf_restyle_space, transport=transport)
                if settings.hf_restyle_space else None)
    splitter = (SpaceVocalSplitter(token, settings.hf_separator_space, transport=transport)
                if settings.hf_separator_space else None)
    return restyler, splitter


def build_services(
    settings: Settings,
    *,
    llm_providers: list[ChatProvider] | None = None,
    music_providers: list[MusicProvider] | None = None,
    transport: httpx.BaseTransport | None = None,
    guard: PromptGuard | object | None = _DEFAULT,
    transcriber: Transcriber | object | None = _DEFAULT,
    separator: Separator | object | None = _DEFAULT,
    converter: VoiceConverter | object | None = _DEFAULT,
    recognizers: list[Recognizer] | None = None,
    tagger: AudioTagger | object | None = _DEFAULT,
    restyler: Restyler | object | None = _DEFAULT,
    splitter: VocalSplitter | object | None = _DEFAULT,
) -> Services:
    db = Database(settings.database_url)
    files = FileService(db, LocalBlobStore(Path(settings.storage_dir)))
    metrics = AIMetrics()

    if llm_providers is None:
        llm_providers = build_providers(settings, transport)
    if music_providers is None:
        music_providers = build_music_providers(settings, transport)
    if not llm_providers:
        log.warning("no LLM provider configured: set GROQ_API_KEY or GEMINI_API_KEY")
    if not music_providers:
        log.warning("no music provider configured: set FAL_KEY or REPLICATE_API_TOKEN")

    gateway = LLMGateway(llm_providers, metrics=metrics)
    if guard is _DEFAULT:
        guard = build_prompt_guard(settings, metrics, transport)
    lyrics = LyricsService(gateway, guard)
    router = MusicRouter(music_providers, metrics=metrics)
    base = settings.public_base_url.rstrip("/")
    music = MusicService(
        router, files, gateway if gateway.configured else None, lyrics,
        output_url=lambda file_id: f"{base}/v1/files/{file_id}/download",
        audio_format=settings.music_audio_format, guard=guard,
    )

    if transcriber is _DEFAULT:
        transcriber = (
            GroqWhisperTranscriber(settings.groq_api_key.get_secret_value(), settings.asr_model,
                                   transport=transport)
            if settings.groq_api_key else None
        )
    voices = VoiceService(db, files, transcriber, VoiceSettings(
        consent_ttl_s=settings.consent_ttl_s, consent_min_ratio=settings.consent_min_ratio,
        ready_reference_s=settings.voice_ready_reference_s))

    available = {"itunes": ITunesSearch(settings.itunes_country, transport=transport),
                 "deezer": DeezerSearch(transport=transport)}
    songs = SongSearchService(
        [available[n] for n in _csv(settings.song_search_providers) if n in available], metrics,
        previews=PreviewFetcher(transport=transport),
        full_song=JioSaavnFullSong(transport=transport)
        if settings.full_song_provider == "jiosaavn" else None)

    if separator is _DEFAULT:
        separator = build_separator(settings, transport)
    separation = SeparationService(db, files, separator)
    if converter is _DEFAULT:
        converter = build_converter(settings, transport)
    agent = VoiceAgent(db, converter, similarity_threshold=settings.agent_similarity_threshold,
                       max_attempts=settings.agent_max_attempts)
    studio = StudioService(db, files, voices, separation, agent,
                           output_url=lambda file_id: f"{base}/v1/files/{file_id}/download",
                           audio_format=settings.music_audio_format, music=music,
                           # the free GPU Space has a short per-call time limit
                           max_cover_s=60.0 if isinstance(converter, HFSpaceSeedVC) else 300.0)

    if tagger is _DEFAULT:
        tagger = build_tagger(settings)
    analysis = AnalysisService(db, files, tagger=tagger)
    mixer = MixService(files, analysis,
                       output_url=lambda file_id: f"{base}/v1/files/{file_id}/download",
                       audio_format=settings.music_audio_format)

    if recognizers is None:
        recognizers = []
        if settings.recognition_space_url:
            recognizers.append(SpaceShazam(settings.recognition_space_url, transport=transport))
        if settings.rapidapi_key:
            recognizers.append(RapidShazam(settings.rapidapi_key.get_secret_value(),
                                           settings.shazam_host, transport=transport))
    recognition = RecognitionService(recognizers)
    voice_to_beat = VoiceToBeatService(
        files, music if router.configured else None,
        output_url=lambda file_id: f"{base}/v1/files/{file_id}/download",
        audio_format=settings.music_audio_format)

    built_restyler, built_splitter = build_spaces(settings, transport)
    style_transfer = StyleTransferService(
        files, built_restyler if restyler is _DEFAULT else restyler,
        output_url=lambda file_id: f"{base}/v1/files/{file_id}/download",
        audio_format=settings.music_audio_format)
    remix = RemixService(
        files, music if router.configured else None,
        built_splitter if splitter is _DEFAULT else splitter,
        output_url=lambda file_id: f"{base}/v1/files/{file_id}/download",
        audio_format=settings.music_audio_format)

    jobs = JobService(db, workers=settings.job_workers)
    jobs.register("generate", GenerateParams, lambda p, ctx: music.generate(p, ctx))
    jobs.register("song", SongParams, lambda p, ctx: music.song(p, ctx))
    jobs.register("mix", MixParams, lambda p, ctx: mixer.mix(p, ctx),
                  precheck=lambda p, client_id: mixer.check(p, client_id))
    jobs.register("cover", CoverParams, lambda p, ctx: studio.cover(p, ctx),
                  precheck=lambda p, client_id: studio.check_cover(p, client_id))
    jobs.register("voice_song", VoiceSongParams, lambda p, ctx: studio.voice_song(p, ctx),
                  precheck=lambda p, client_id: studio.check_voice_song(p, client_id))
    jobs.register("voice_to_beat", VoiceToBeatParams, lambda p, ctx: voice_to_beat.run(p, ctx),
                  precheck=lambda p, client_id: voice_to_beat.check(p, client_id))
    jobs.register("style_transfer", StyleTransferParams,
                  lambda p, ctx: style_transfer.run(p, ctx),
                  precheck=lambda p, client_id: style_transfer.check(p, client_id))
    jobs.register("remix", RemixParams, lambda p, ctx: remix.run(p, ctx),
                  precheck=lambda p, client_id: remix.check(p, client_id))

    return Services(settings, db, files, jobs, metrics, gateway, lyrics, router, music, guard,
                    voices, songs, separation, converter, agent, studio, analysis, mixer,
                    recognition, voice_to_beat, style_transfer, remix)


def build_separator(settings: Settings,
                    transport: httpx.BaseTransport | None = None) -> Separator | None:
    hf_ok = settings.hf_token is not None and settings.env != "test"
    if settings.separation_provider == "hfspace" and hf_ok and settings.hf_separator_space:
        return HFSpaceSeparator(settings.hf_token.get_secret_value(),
                                settings.hf_separator_space, transport=transport)
    if settings.separation_provider == "fal" and settings.fal_key:
        return FalDemucsSeparator(settings.fal_key.get_secret_value(),
                                  demucs_model=settings.demucs_model, transport=transport)
    if settings.separation_provider == "mock":
        if settings.env in {"local", "test"}:
            return MockSeparator()
        log.warning("separation provider 'mock' ignored outside local/test environments")
    return None


def build_converter(settings: Settings,
                    transport: httpx.BaseTransport | None = None) -> VoiceConverter | None:
    hf_ok = settings.hf_token is not None and settings.env != "test"
    if settings.voice_converter == "hfspace" and hf_ok and settings.hf_seedvc_space:
        return HFSpaceSeedVC(settings.hf_token.get_secret_value(), settings.hf_seedvc_space,
                             transport=transport)
    if settings.voice_converter == "modal" and settings.seedvc_url and settings.seedvc_token:
        return ModalSeedVC(settings.seedvc_url, settings.seedvc_token.get_secret_value(),
                           transport=transport)
    if settings.voice_converter == "mock":
        if settings.env in {"local", "test"}:
            return MockConverter()
        log.warning("voice converter 'mock' ignored outside local/test environments")
    return None


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]
