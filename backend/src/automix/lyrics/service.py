"""Lyrics generation: guardrails -> prompt -> LLM gateway -> parse/validate -> response."""

from __future__ import annotations

from automix.ai.gateway import LLMGateway, LLMRequest
from automix.ai.guardrails import check_input, sanitize_text
from automix.ai.prompt_guard import PromptGuard
from automix.lyrics.formatting import ParsedLyrics, fit_length, parse_lyrics, validate
from automix.lyrics.prompts import SYSTEM_PROMPT, build_user_prompt
from automix.lyrics.schemas import LyricsRequest, LyricsResponse, LyricsSection

# Output budgets per structure keep token spend proportional to what's asked for.
MAX_TOKENS = {"short": 600, "standard": 1100, "long": 1500}


def sanitize_request(req: LyricsRequest) -> LyricsRequest:
    cleaned = req.model_copy(update={
        "prompt": sanitize_text(req.prompt, 1000),
        "subject": sanitize_text(req.subject, 300),
        "genre": sanitize_text(req.genre, 40),
        "mood": sanitize_text(req.mood, 40),
        "language": sanitize_text(req.language, 40),
        "title": sanitize_text(req.title, 120),
    })
    check_input(" \n".join([cleaned.prompt, cleaned.subject, cleaned.title, cleaned.genre,
                            cleaned.mood, cleaned.language]))
    return cleaned


class LyricsService:
    def __init__(self, gateway: LLMGateway, guard: PromptGuard | None = None):
        self.gateway = gateway
        self.guard = guard

    def generate(self, req: LyricsRequest) -> LyricsResponse:
        req = sanitize_request(req)  # layer 1: sanitise + pattern rules
        if self.guard is not None:  # layer 2: ML classifier on the free-text fields
            self.guard.check("\n".join(t for t in (req.prompt, req.subject, req.title) if t))

        def parse(text: str) -> ParsedLyrics:
            parsed = parse_lyrics(text, fallback_title=req.title or "Untitled")
            validate(parsed)
            return fit_length(parsed)

        result = self.gateway.complete(
            LLMRequest(
                task="lyrics",
                system=SYSTEM_PROMPT,
                user=build_user_prompt(req),
                temperature=0.9,
                max_tokens=MAX_TOKENS[req.structure],
                tier="quality",
            ),
            parse,
        )
        parsed = result.value
        if req.title:
            parsed.title = req.title
        return LyricsResponse(
            title=parsed.title,
            lyrics=parsed.to_text(),
            sections=[LyricsSection(name=n, lines=ls) for n, ls in parsed.sections],
            provider=result.completion.provider,
            model=result.completion.model,
        )
