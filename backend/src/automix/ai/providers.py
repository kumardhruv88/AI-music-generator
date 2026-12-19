"""LLM chat providers. Groq, Gemini, OpenRouter and Ollama all expose the OpenAI
chat-completions protocol, so one client covers every free option."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from automix.errors import ProviderError
from automix.settings import Settings


class RetryableProviderError(ProviderError):
    """Transient failure (rate limit, 5xx, network): worth retrying or failing over."""


@dataclass(frozen=True)
class Completion:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False


class ChatProvider(Protocol):
    name: str
    model: str  # quality tier
    fast_model: str  # cheap/fast tier for simple tasks

    def complete(
        self, system: str, user: str, *, model: str, temperature: float, max_tokens: int
    ) -> Completion: ...


def estimate_tokens(text: str) -> int:
    """Provider-agnostic estimate (~4 characters per token for English)."""
    return max(1, len(text) // 4)


@dataclass
class OpenAICompatibleProvider:
    name: str
    base_url: str
    model: str
    fast_model: str
    api_key: str | None = None
    timeout_s: float = 45.0
    transport: httpx.BaseTransport | None = None
    # Reasoning models (e.g. gpt-oss) think before answering. Low effort keeps latency and
    # token spend down; the extra budget stops hidden reasoning from truncating the answer.
    reasoning_effort: str | None = None
    reasoning_model_prefixes: tuple[str, ...] = ("openai/gpt-oss",)
    reasoning_token_headroom: int = 1024

    def is_reasoning_model(self, model: str) -> bool:
        return model.startswith(self.reasoning_model_prefixes)

    def complete(
        self, system: str, user: str, *, model: str, temperature: float, max_tokens: int
    ) -> Completion:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort and self.is_reasoning_model(model):
            payload["reasoning_effort"] = self.reasoning_effort
            payload["max_tokens"] = max_tokens + self.reasoning_token_headroom
        started = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
                response = client.post(
                    self.base_url.rstrip("/") + "/chat/completions", json=payload, headers=headers
                )
        except httpx.HTTPError as exc:
            raise RetryableProviderError(
                f"{self.name}: network error ({exc.__class__.__name__})."
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code == 429 or response.status_code >= 500:
            raise RetryableProviderError(f"{self.name}: HTTP {response.status_code}")
        if response.status_code != 200:
            raise ProviderError(f"{self.name}: HTTP {response.status_code} {_short(response.text)}")
        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: unexpected response shape.") from exc
        if not isinstance(text, str) or not text.strip():
            raise RetryableProviderError(f"{self.name}: empty completion.")
        usage = body.get("usage") or {}
        return Completion(
            text=text,
            provider=self.name,
            model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or estimate_tokens(system + user)),
            completion_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
            latency_ms=latency_ms,
        )


def _short(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text[:limit] + ("…" if len(text) > limit else "")


def build_providers(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> list[ChatProvider]:
    """Providers in the configured order; those without credentials are skipped."""
    t = settings.llm_timeout_seconds
    available: dict[str, ChatProvider] = {}
    if settings.groq_api_key:
        available["groq"] = OpenAICompatibleProvider(
            "groq", "https://api.groq.com/openai/v1", settings.groq_model,
            settings.groq_fast_model, settings.groq_api_key.get_secret_value(), t, transport,
            reasoning_effort=settings.groq_reasoning_effort)
    if settings.gemini_api_key:
        available["gemini"] = OpenAICompatibleProvider(
            "gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
            settings.gemini_model, settings.gemini_fast_model,
            settings.gemini_api_key.get_secret_value(), t, transport)
    if settings.openrouter_api_key:
        available["openrouter"] = OpenAICompatibleProvider(
            "openrouter", "https://openrouter.ai/api/v1", settings.openrouter_model,
            settings.openrouter_model, settings.openrouter_api_key.get_secret_value(), t,
            transport)
    if settings.ollama_base_url:
        available["ollama"] = OpenAICompatibleProvider(
            "ollama", settings.ollama_base_url.rstrip("/") + "/v1", settings.ollama_model,
            settings.ollama_model, None, t, transport)
    return [available[n] for n in settings.llm_provider_list if n in available]
