"""Music generation request/response models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

AudioFormat = Literal["wav", "mp3", "flac"]


class GenerateParams(BaseModel):
    """Public parameters for prompt-to-music (job type "generate")."""

    prompt: str = Field(min_length=3, max_length=500)
    lyrics: str = Field(default="", max_length=4000)
    duration: float = Field(default=30, ge=10, le=240)
    bpm: int | None = Field(default=None, ge=40, le=220)
    key: str | None = Field(default=None, max_length=20, description="e.g. 'A minor', 'F# Major'")
    instrumental: bool | None = Field(
        default=None, description="Default: instrumental when no lyrics are given."
    )
    vocal_language: str = Field(default="en", max_length=8)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    inference_steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=1, le=15)
    enhance_prompt: bool = True


class SongParams(BaseModel):
    """One prompt -> lyrics + full song (job type "song")."""

    prompt: str = Field(min_length=3, max_length=500)
    genre: str = Field(default="pop", max_length=40)
    mood: str = Field(default="uplifting", max_length=40)
    language: str = Field(default="English", max_length=40)
    vocal_language: str = Field(default="en", max_length=8)
    duration: float = Field(default=60, ge=10, le=240)
    bpm: int | None = Field(default=None, ge=40, le=220)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class GenerateResult(BaseModel):
    output_file_id: str
    output_url: str
    prompt: str
    caption: str
    lyrics: str
    duration: float
    bpm: int | None = None
    key: str | None = None
    seed: int | None = None
    provider: str
    model: str
    sample_rate: int = 44100
    title: str | None = None
    message: str = "AI music generated successfully."


@dataclass
class MusicRequest:
    """Provider-neutral request after prompt building and guardrails."""

    caption: str
    lyrics: str  # "[Instrumental]" for instrumentals
    duration: float
    bpm: int | None = None
    key_scale: str | None = None
    vocal_language: str = "en"
    seed: int | None = None
    inference_steps: int | None = None
    guidance_scale: float | None = None
    thinking: bool = True  # let the model's own LM plan the song (costs more on fal)
    audio_format: AudioFormat = "wav"

    @property
    def instrumental(self) -> bool:
        return self.lyrics.strip().lower() in {"", "[instrumental]", "[inst]"}


@dataclass
class MusicResult:
    audio: bytes
    ext: str
    provider: str
    model: str
    seed: int | None = None
    bpm: int | None = None
    key_scale: str | None = None
    duration: float | None = None
    extra: dict[str, object] = field(default_factory=dict)
