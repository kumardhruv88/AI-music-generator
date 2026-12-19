"""Application settings, loaded from environment variables and an optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTOMIX_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    env: Literal["local", "test", "staging", "production"] = "local"
    log_level: str = "INFO"

    # Persistence
    database_url: str = "sqlite:///./data/automix.db"
    storage_dir: Path = Path("./data/files")

    # HTTP
    public_base_url: str = "http://localhost:8000"
    cors_origins: str = "http://localhost:5173,https://ai-music-generator-blond.vercel.app"
    cors_origin_regex: str | None = r"https://[a-z0-9-]+\.vercel\.app"

    # Jobs
    job_workers: int = Field(default=2, ge=1, le=16)
    compat_wait_seconds: float = Field(default=600.0, gt=0)

    # Lyrics (LLM providers are tried in order; providers without a key are skipped)
    llm_providers: str = "groq,gemini,openrouter,ollama"
    llm_timeout_seconds: float = 45.0
    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_GROQ_API_KEY", "GROQ_API_KEY")
    )
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_GEMINI_API_KEY", "GEMINI_API_KEY")
    )
    gemini_model: str = "gemini-2.5-flash"
    gemini_fast_model: str = "gemini-2.5-flash-lite"
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("AUTOMIX_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"),
    )
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    ollama_base_url: str | None = None
    ollama_model: str = "qwen3:4b"

    # Music generation
    music_provider: Literal["acestep", "mock"] = "mock"
    acestep_base_url: str | None = None
    acestep_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_ACESTEP_API_KEY", "ACESTEP_API_KEY")
    )
    acestep_timeout_seconds: float = 900.0
    acestep_poll_seconds: float = 2.0
    music_audio_format: Literal["wav", "mp3", "flac"] = "wav"

    # Abuse protection (per client IP, per hour)
    rate_limit_lyrics_per_hour: int = 60
    rate_limit_generate_per_hour: int = 20

    @property
    def cors_origin_list(self) -> list[str]:
        return _split_csv(self.cors_origins)

    @property
    def llm_provider_list(self) -> list[str]:
        return _split_csv(self.llm_providers)


@lru_cache
def get_settings() -> Settings:
    return Settings()
