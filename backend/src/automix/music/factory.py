"""Build the configured music providers from settings."""

from __future__ import annotations

import logging

import httpx

from automix.music.beatbank import BeatBankProvider
from automix.music.providers import (
    AceStepServerProvider,
    FalAceStepProvider,
    HFSpaceAceStepProvider,
    MockMusicProvider,
    MusicProvider,
    ReplicateAceStepProvider,
)
from automix.settings import Settings

log = logging.getLogger(__name__)


def build_music_providers(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> list[MusicProvider]:
    timeout, poll = settings.music_timeout_seconds, settings.music_poll_seconds
    available: dict[str, MusicProvider] = {}
    if settings.env not in {"test"} or settings.hf_token:
        # Public Spaces work without a token too, but with a tiny anonymous GPU allowance.
        token = settings.hf_token.get_secret_value() if settings.hf_token else None
        available["hfspace"] = HFSpaceAceStepProvider(
            token, settings.hf_music_space, max(timeout, 300.0), transport)
    if settings.fal_key:
        available["fal"] = FalAceStepProvider(
            settings.fal_key.get_secret_value(), settings.fal_model, timeout, poll, transport)
    if settings.replicate_api_token:
        available["replicate"] = ReplicateAceStepProvider(
            settings.replicate_api_token.get_secret_value(), settings.replicate_version,
            timeout, poll, transport)
    if settings.acestep_base_url:
        key = settings.acestep_api_key.get_secret_value() if settings.acestep_api_key else None
        available["acestep"] = AceStepServerProvider(
            settings.acestep_base_url, key, timeout, poll, transport)
    if settings.beat_bank_url:
        available["beatbank"] = BeatBankProvider(settings.beat_bank_url, transport=transport)
    if settings.env in {"local", "test"}:
        available["mock"] = MockMusicProvider()
    elif "mock" in settings.music_provider_list:
        log.warning("music provider 'mock' ignored outside local/test environments")

    return [available[n] for n in settings.music_provider_list if n in available]
