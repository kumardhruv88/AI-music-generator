"""Request/response models for lyrics generation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Structure = Literal["short", "standard", "long"]


class LyricsRequest(BaseModel):
    prompt: str = Field(
        default="",
        max_length=1000,
        description="Free-form idea, e.g. 'a breakup song about leaving Mumbai at night'.",
    )
    subject: str = Field(default="", max_length=300, description="Topic (LyricsPage field).")
    genre: str = Field(default="pop", min_length=2, max_length=40)
    mood: str = Field(default="chill", min_length=2, max_length=40)
    language: str = Field(default="English", min_length=2, max_length=40)
    bpm: int | None = Field(default=None, ge=40, le=220)
    structure: Structure = "standard"
    title: str = Field(default="", max_length=120)

    @field_validator("prompt", "subject", "genre", "mood", "language", "title")
    @classmethod
    def _strip(cls, value: str) -> str:
        return " ".join(value.split())


class LyricsSection(BaseModel):
    name: str
    lines: list[str]


class LyricsResponse(BaseModel):
    title: str
    lyrics: str = Field(description="Plain text with [Section] headers; ACE-Step compatible.")
    sections: list[LyricsSection]
    provider: str
    model: str
