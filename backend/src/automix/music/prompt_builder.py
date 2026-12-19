"""Turn a user's free-text music prompt into a provider-ready request.

Token/cost optimisation: ACE-Step's built-in "thinking" LM rewrites short prompts, but on
fal.ai it doubles the price. When an LLM gateway is available we instead expand short
prompts with a *fast-tier, low-temperature, cached* LLM call (free on Groq/Gemini) and turn
thinking off. Long, detailed prompts are used as-is (no LLM call at all).
"""

from __future__ import annotations

import logging
import re

from automix.ai.gateway import LLMGateway, LLMRequest
from automix.ai.guardrails import (
    UNTRUSTED_DATA_NOTICE,
    check_input,
    sanitize_text,
    wrap_untrusted,
)
from automix.ai.prompt_guard import PromptGuard
from automix.errors import AppError
from automix.lyrics.formatting import parse_lyrics
from automix.music.schemas import AudioFormat, GenerateParams, MusicRequest

log = logging.getLogger(__name__)

MAX_CAPTION_CHARS = 500  # ACE-Step limit is 512
ENHANCE_BELOW_WORDS = 14

_BPM = re.compile(r"\b(\d{2,3})\s*(?:bpm|beats per minute)\b", re.I)
# Note letter is case-sensitive on purpose: "in a dark mood" must not parse as A major.
_KEY = re.compile(
    r"\b(?i:in|key(?: of)?)\s+([A-G](?:#|b|♯|♭)?)\s*(?i:(major|minor|maj|min|m))?\b")

CAPTION_SYSTEM = (
    "You write captions for a text-to-music model. Given a short music idea, reply with ONE "
    "line (max 60 words) listing comma-separated descriptors: genre and subgenre, mood, "
    "tempo feel, lead and supporting instruments, drum style, bass, production style, and "
    "vocal style (or 'instrumental'). No sentences, no quotes, no artist names.\n\n"
    + UNTRUSTED_DATA_NOTICE
)


def extract_bpm(text: str) -> int | None:
    match = _BPM.search(text)
    if not match:
        return None
    bpm = int(match.group(1))
    return bpm if 40 <= bpm <= 220 else None


def normalize_key(raw: str) -> str | None:
    match = re.fullmatch(
        r"\s*([A-Ga-g])\s*(#|b|♯|♭)?\s*(major|minor|maj|min|m)?\s*", raw or "", re.I)
    if not match:
        return None
    note = match.group(1).upper() + {"♯": "#", "♭": "b"}.get(match.group(2) or "",
                                                              match.group(2) or "")
    quality = (match.group(3) or "major").lower()
    return f"{note} {'Minor' if quality in {'minor', 'min', 'm'} else 'Major'}"


def extract_key(text: str) -> str | None:
    match = _KEY.search(text)
    if not match:
        return None
    return normalize_key(f"{match.group(1)} {match.group(2) or ''}")


def prepare_lyrics(lyrics: str, instrumental: bool | None) -> str:
    text = sanitize_text(lyrics, 4000)
    if instrumental or (instrumental is None and not text):
        return "[Instrumental]"
    parsed = parse_lyrics(text)
    # Keep user formatting when it has no recognisable sections (e.g. a plain poem).
    return parsed.to_text() if parsed.sections else text


# Unicode hyphens/dashes LLMs like to emit (U+2010-U+2015, U+2212) -> ASCII hyphen.
_DASHES = re.compile("[\u2010-\u2015\u2212]")


def _clean_caption(text: str) -> str:
    text = _DASHES.sub("-", text)
    text = " ".join(text.replace("\n", ", ").split()).strip(" \"'.")
    if len(text) > MAX_CAPTION_CHARS:
        text = text[:MAX_CAPTION_CHARS].rsplit(",", 1)[0]
    return text


def enhance_caption(gateway: LLMGateway | None, prompt: str, instrumental: bool) -> str | None:
    if gateway is None or not gateway.configured:
        return None
    vocal_hint = "instrumental" if instrumental else "with vocals"
    try:
        result = gateway.complete(
            LLMRequest(
                task="caption",
                system=CAPTION_SYSTEM,
                user=f"Music idea ({vocal_hint}):\n{wrap_untrusted('idea', prompt)}",
                temperature=0.2,  # deterministic -> cacheable
                max_tokens=120,
                tier="fast",
                max_input_tokens=600,
            ),
            _validate_caption,
        )
    except AppError as exc:
        log.warning("caption enhancement skipped: %s", exc.detail)
        return None
    return result.value


def _validate_caption(text: str) -> str:
    caption = _clean_caption(text)
    if len(caption) < 10 or caption.count(",") < 2:
        raise ValueError("Caption is not a descriptor list.")
    return caption


def build_music_request(
    params: GenerateParams,
    *,
    gateway: LLMGateway | None,
    audio_format: AudioFormat = "wav",
    guard: PromptGuard | None = None,
) -> MusicRequest:
    prompt = sanitize_text(params.prompt, 500)
    lyrics_in = sanitize_text(params.lyrics, 4000)
    check_input(prompt, allow_voice_reference=False)
    if guard is not None:
        # Only the prompt can reach an LLM (caption enhancement); lyrics go straight to the
        # music model, so classifying them would add latency and false positives for nothing.
        guard.check(prompt)
    if lyrics_in:
        check_input(lyrics_in)

    lyrics = prepare_lyrics(lyrics_in, params.instrumental)
    instrumental = lyrics == "[Instrumental]"
    bpm = params.bpm or extract_bpm(prompt)
    key = normalize_key(params.key) if params.key else extract_key(prompt)

    caption = _clean_caption(prompt)
    thinking = True
    if params.enhance_prompt and len(prompt.split()) < ENHANCE_BELOW_WORDS:
        enhanced = enhance_caption(gateway, prompt, instrumental)
        if enhanced:
            caption, thinking = enhanced, False
    elif len(prompt.split()) >= ENHANCE_BELOW_WORDS:
        thinking = False  # detailed prompt: skip the model's (paid) planning step

    if instrumental and "instrumental" not in caption.lower():
        caption = _clean_caption(f"{caption}, instrumental")

    return MusicRequest(
        caption=caption,
        lyrics=lyrics,
        duration=float(params.duration),
        bpm=bpm,
        key_scale=key,
        vocal_language=params.vocal_language,
        seed=params.seed,
        inference_steps=params.inference_steps,
        guidance_scale=params.guidance_scale,
        thinking=thinking,
        audio_format=audio_format,
    )
