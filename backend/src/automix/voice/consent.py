"""Spoken consent before any voice cloning (the "voice captcha" pattern).

The user reads a phrase containing random code words. Speech-to-text (Whisper on Groq) must
return the phrase closely enough and contain every code word. This proves a live person
agreed, on this recording, to have *their own* voice modelled: a pre-recorded clip of
someone else can't contain today's random words.
"""

from __future__ import annotations

import re
import secrets
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from typing import Protocol

import httpx

from automix.ai.providers import RetryableProviderError
from automix.errors import ProviderError

# Short, common, phonetically distinct words that ASR transcribes reliably. Avoid words with a
# near-homophone ("amber" came back as "Ember" in a live Whisper test).
CODE_WORDS = (
    "river", "violet", "canyon", "maple", "harbor", "silver", "falcon", "meadow",
    "copper", "lantern", "orchid", "summit", "pepper", "garden", "thunder", "velvet", "island",
    "rocket", "willow", "ocean", "marble", "sunset", "forest", "planet", "melody", "crystal",
    "dragon", "honey", "winter",
)
NUMBER_WORDS = ("two", "three", "four", "five", "six", "seven", "eight", "nine")

PHRASE = (
    "I agree that AutoMix AI may create a model of my own voice from my recordings. "
    "My code words are {codes}."
)


@dataclass(frozen=True)
class Challenge:
    phrase: str
    codes: list[str]
    expires_at: datetime

    def to_dict(self) -> dict:
        return {"phrase": self.phrase, "codes": self.codes,
                "expires_at": self.expires_at.isoformat(), "attempts": 0}


@dataclass(frozen=True)
class ConsentCheck:
    ok: bool
    ratio: float
    missing_codes: list[str]
    transcript: str


def new_challenge(ttl_s: float = 900, n_codes: int = 3) -> Challenge:
    rng = secrets.SystemRandom()
    codes = [*rng.sample(CODE_WORDS, n_codes - 1), rng.choice(NUMBER_WORDS)]
    return Challenge(
        phrase=PHRASE.format(codes=", ".join(codes)),
        codes=codes,
        expires_at=datetime.now(UTC) + timedelta(seconds=ttl_s),
    )


_DIGITS = {str(i): w for i, w in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"))}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\b\d\b", lambda m: _DIGITS[m.group()], text)  # ASR may write "7"
    text = re.sub(r"[^a-z ]+", " ", text)
    return " ".join(text.split())


def verify(transcript: str, phrase: str, codes: list[str], min_ratio: float = 0.8) -> ConsentCheck:
    said, expected = normalise(transcript), normalise(phrase)
    ratio = SequenceMatcher(None, expected, said).ratio()
    words = said.split()
    missing = [c for c in codes if not _heard(c, words)]
    return ConsentCheck(ok=ratio >= min_ratio and not missing, ratio=round(ratio, 3),
                        missing_codes=missing, transcript=transcript)


def _heard(code: str, words: list[str]) -> bool:
    """Exact match for number words (the hard-to-fake part); small ASR spelling slips
    ("falcon" -> "falkon") are tolerated for the others."""
    if code in words:
        return True
    if code in NUMBER_WORDS:
        return False
    return any(SequenceMatcher(None, code, w).ratio() >= WORD_SIMILARITY for w in words)


WORD_SIMILARITY = 0.8


class Transcriber(Protocol):
    name: str

    def transcribe(self, audio: bytes, filename: str) -> str: ...


class GroqWhisperTranscriber:
    """OpenAI-compatible /audio/transcriptions on Groq (free tier)."""

    name = "groq-whisper"

    def __init__(self, api_key: str, model: str = "whisper-large-v3-turbo", *,
                 base_url: str = "https://api.groq.com/openai/v1", timeout_s: float = 30.0,
                 transport: httpx.BaseTransport | None = None):
        self.api_key, self.model = api_key, model
        self.base_url, self.timeout_s, self.transport = base_url.rstrip("/"), timeout_s, transport

    def transcribe(self, audio: bytes, filename: str) -> str:
        started = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
                response = client.post(
                    f"{self.base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data={"model": self.model, "response_format": "json", "temperature": "0",
                          "language": "en"},
                    files={"file": (filename, audio)},
                )
        except httpx.HTTPError as exc:
            raise RetryableProviderError(f"{self.name}: network error") from exc
        if response.status_code == 429 or response.status_code >= 500:
            raise RetryableProviderError(f"{self.name}: HTTP {response.status_code}")
        if response.status_code != 200:
            raise ProviderError(f"{self.name}: HTTP {response.status_code}")
        try:
            text = response.json()["text"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError(f"{self.name}: unexpected response") from exc
        self.last_latency_ms = (time.perf_counter() - started) * 1000
        return str(text).strip()
