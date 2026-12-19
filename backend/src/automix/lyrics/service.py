"""Lyrics generation with validation and provider failover."""

from __future__ import annotations

import logging
import re

from automix.errors import ContentBlocked, ProviderError
from automix.lyrics.formatting import LyricsFormatError, fit_length, parse_lyrics, validate
from automix.lyrics.llm import ChatProvider
from automix.lyrics.prompts import SYSTEM_PROMPT, build_user_prompt
from automix.lyrics.schemas import LyricsRequest, LyricsResponse, LyricsSection

log = logging.getLogger(__name__)

# Narrow, high-precision blocklist. Providers apply their own safety policies on top.
_BLOCKED = re.compile(
    r"\b(child|minor|underage|kid)s?\b.{0,40}\b(sex|sexual|nude|porn)\w*"
    r"|\b(sex|sexual|nude|porn)\w*\b.{0,40}\b(child|minor|underage|kid)s?\b",
    re.IGNORECASE | re.DOTALL,
)

_MAX_TOKENS = {"short": 600, "standard": 1100, "long": 1500}


def check_request_allowed(req: LyricsRequest) -> None:
    text = " ".join([req.prompt, req.subject, req.title])
    if _BLOCKED.search(text):
        raise ContentBlocked("This request can't be processed under our content policy.")


class LyricsService:
    def __init__(self, providers: list[ChatProvider]):
        self.providers = providers

    def generate(self, req: LyricsRequest) -> LyricsResponse:
        check_request_allowed(req)
        if not self.providers:
            raise ProviderError(
                "No lyrics provider is configured. Set GROQ_API_KEY, GEMINI_API_KEY or "
                "OPENROUTER_API_KEY in the backend environment.",
                code="PROVIDER_NOT_CONFIGURED",
            )

        user_prompt = build_user_prompt(req)
        failures: list[str] = []
        for provider in self.providers:
            # One retry per provider: models occasionally ignore the format on the first try.
            for attempt, temperature in enumerate((0.9, 0.7)):
                try:
                    raw = provider.complete(
                        SYSTEM_PROMPT, user_prompt,
                        temperature=temperature, max_tokens=_MAX_TOKENS[req.structure],
                    )
                    parsed = parse_lyrics(raw, fallback_title=req.title or "Untitled")
                    validate(parsed)
                except LyricsFormatError as exc:
                    failures.append(f"{provider.name}: {exc}")
                    log.warning("bad lyrics format (attempt %d): %s", attempt + 1, exc,
                                extra={"provider": provider.name})
                    continue
                except ProviderError as exc:
                    failures.append(exc.detail)
                    log.warning("provider failed: %s", exc.detail,
                                extra={"provider": provider.name})
                    break  # try the next provider
                parsed = fit_length(parsed)
                if req.title:
                    parsed.title = req.title
                return LyricsResponse(
                    title=parsed.title,
                    lyrics=parsed.to_text(),
                    sections=[LyricsSection(name=n, lines=ls) for n, ls in parsed.sections],
                    provider=provider.name,
                    model=provider.model,
                )

        raise ProviderError("All lyrics providers failed: " + " | ".join(failures))
