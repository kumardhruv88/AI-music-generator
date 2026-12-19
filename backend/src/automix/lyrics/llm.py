"""LLM chat providers. Groq, Gemini, OpenRouter and Ollama all speak the OpenAI
chat-completions protocol, so one client class covers every free option."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

from automix.errors import ProviderError
from automix.settings import Settings

log = logging.getLogger(__name__)


class ChatProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str, *, temperature: float, max_tokens: int) -> str: ...


@dataclass
class OpenAICompatibleProvider:
    name: str
    base_url: str
    model: str
    api_key: str | None = None
    timeout_s: float = 45.0
    transport: httpx.BaseTransport | None = None

    def complete(self, system: str, user: str, *, temperature: float, max_tokens: int) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        url = self.base_url.rstrip("/") + "/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
                response = client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name}: network error ({exc.__class__.__name__}).") from exc

        if response.status_code != 200:
            raise ProviderError(f"{self.name}: HTTP {response.status_code} {_short(response.text)}")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: unexpected response shape.") from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(f"{self.name}: empty completion.")
        return content


def _short(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text[:limit] + ("…" if len(text) > limit else "")


def build_providers(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> list[ChatProvider]:
    """Build providers in the configured order, skipping any without credentials."""
    timeout = settings.llm_timeout_seconds
    available: dict[str, ChatProvider] = {}
    if settings.groq_api_key:
        available["groq"] = OpenAICompatibleProvider(
            "groq", "https://api.groq.com/openai/v1", settings.groq_model,
            settings.groq_api_key.get_secret_value(), timeout, transport)
    if settings.gemini_api_key:
        available["gemini"] = OpenAICompatibleProvider(
            "gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
            settings.gemini_model, settings.gemini_api_key.get_secret_value(), timeout, transport)
    if settings.openrouter_api_key:
        available["openrouter"] = OpenAICompatibleProvider(
            "openrouter", "https://openrouter.ai/api/v1", settings.openrouter_model,
            settings.openrouter_api_key.get_secret_value(), timeout, transport)
    if settings.ollama_base_url:
        available["ollama"] = OpenAICompatibleProvider(
            "ollama", settings.ollama_base_url.rstrip("/") + "/v1", settings.ollama_model,
            None, timeout, transport)

    ordered = [available[n] for n in settings.llm_provider_list if n in available]
    log.info("lyrics providers: %s", [p.name for p in ordered] or "none configured")
    return ordered
