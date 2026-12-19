"""Application settings, loaded from environment variables and an optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parents[2]


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTOMIX_",
        # Repo-root .env first, then backend/.env (later files win). Real env vars beat both.
        env_file=(_BACKEND_DIR.parent / ".env", _BACKEND_DIR / ".env"),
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
    groq_model: str = "openai/gpt-oss-120b"
    groq_fast_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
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

    # Music generation (providers are tried in order; unconfigured ones are skipped).
    # "mock" synthesises a test beat locally and is only honoured in local/test envs.
    music_providers: str = "hfspace,fal,replicate,acestep,beatbank"
    hf_token: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_HF_TOKEN", "HF_TOKEN"))
    # Pre-rendered beats (infra/kaggle/beat_bank) served when no live generator answers;
    # base URL holding manifest.json and the MP3s. Empty turns the bank off.
    beat_bank_url: str = ""
    hf_music_space: str = "victor/ace-step-jam"  # free ZeroGPU Space running ACE-Step 1.5
    # Audio-in models for style transfer / remix on free ZeroGPU Spaces (need HF_TOKEN);
    # "" disables one, leaving the on-server studio fallback.
    hf_restyle_space: str = "ACE-Music/ACE-Step"  # ACE-Step v1 Audio2Audio
    hf_separator_space: str = "r3gm/Audio_separator"  # vocal / instrumental split
    hf_seedvc_space: str = "Plachta/Seed-VC"  # singing voice conversion (Voice Studio)
    fal_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_FAL_KEY", "FAL_KEY")
    )
    fal_model: str = "fal-ai/ace-step-1.5"
    # Stem separation for covers: "fal" (Demucs on fal.ai, uses FAL_KEY), "mock" (local/test
    # only) or "none".
    separation_provider: Literal["hfspace", "fal", "mock", "none"] = "hfspace"
    demucs_model: str = "htdemucs"
    # Voice conversion: our Seed-VC app on Modal (infra/modal/seed_vc_app.py), "mock" in
    # local/test, or "none".
    voice_converter: Literal["hfspace", "modal", "mock", "none"] = "hfspace"
    seedvc_url: str | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_SEEDVC_URL", "SEEDVC_URL"))
    agent_similarity_threshold: float = Field(default=0.6, ge=0, le=1)  # retry below this
    agent_max_attempts: int = Field(default=2, ge=1, le=3)  # bounded GPU cost per render
    seedvc_token: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_SEEDVC_TOKEN", "SEEDVC_TOKEN"))
    replicate_api_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("AUTOMIX_REPLICATE_API_TOKEN", "REPLICATE_API_TOKEN"),
    )
    replicate_version: str = (
        "fishaudio/ace-step-1.5:4469141c115f136a809884f6ccde7c9cd54f76e32f7621d137667cefa80f1fbe"
    )
    acestep_base_url: str | None = None
    acestep_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_ACESTEP_API_KEY", "ACESTEP_API_KEY")
    )
    music_timeout_seconds: float = 900.0
    music_poll_seconds: float = 2.0
    music_audio_format: Literal["wav", "mp3", "flac"] = "wav"

    # Layer-2 prompt-injection classifier (Llama Prompt Guard 2 on Groq; needs GROQ_API_KEY)
    prompt_guard_enabled: bool = True
    prompt_guard_model: str = "meta-llama/llama-prompt-guard-2-86m"
    prompt_guard_threshold: float = Field(default=0.8, gt=0, lt=1)
    prompt_guard_fail_closed: bool = False

    # Voice Studio (F10-F12)
    asr_model: str = "whisper-large-v3-turbo"  # consent phrase check, on Groq
    consent_ttl_s: float = Field(default=900, gt=0)
    consent_min_ratio: float = Field(default=0.8, gt=0, le=1)
    voice_ready_reference_s: float = Field(default=8.0, gt=0)

    # Song search (keyless catalogues, tried in order)
    song_search_providers: str = "itunes,deezer"
    itunes_country: str = Field(default="IN", min_length=2, max_length=2)
    # Full-length audio for covers, so users needn't find an MP3. Unofficial source: testing only.
    full_song_provider: Literal["jiosaavn", "none"] = "none"

    # Uploads
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    max_upload_duration_s: float = Field(default=900, gt=0)

    # Abuse protection (per client IP, per hour)
    rate_limit_lyrics_per_hour: int = 60
    rate_limit_generate_per_hour: int = 20
    rate_limit_upload_per_hour: int = 60
    rate_limit_search_per_hour: int = 300
    rate_limit_analyze_per_hour: int = 120
    rate_limit_recognize_per_hour: int = 30  # the free Shazam plan is 2,500/month in total

    # Song recognition (F05): Shazam Song Recognition API on RapidAPI
    rapidapi_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTOMIX_RAPIDAPI_KEY", "RAPIDAPI_KEY"))
    shazam_host: str = "shazam-song-recognition-api.p.rapidapi.com"
    # The original recogniser (Shazam Core via a Hugging Face Space), tried first; "" turns it off
    recognition_space_url: str = "https://bharatverse11-song-detection.hf.space"

    # Genre / mood / instrument / vocal tagging: an EfficientAT AudioSet model run with
    # onnxruntime on CPU ("mn04_as" is smaller and faster, "none" turns tagging off).
    tagger_model: Literal["mn10_as", "mn04_as", "none"] = "mn10_as"
    # Number of reverse proxies in front of the API (Render = 1). Their X-Forwarded-For entry is
    # trusted for the client IP; 0 means use the socket peer (spoofing-safe default).
    trusted_proxy_hops: int = Field(default=0, ge=0, le=5)
    # When set, GET /v1/metrics/ai requires "Authorization: Bearer <token>".
    metrics_token: SecretStr | None = None

    @property
    def cors_origin_list(self) -> list[str]:
        return _split_csv(self.cors_origins)

    @property
    def llm_provider_list(self) -> list[str]:
        return _split_csv(self.llm_providers)

    @property
    def music_provider_list(self) -> list[str]:
        return _split_csv(self.music_providers)


@lru_cache
def get_settings() -> Settings:
    return Settings()
