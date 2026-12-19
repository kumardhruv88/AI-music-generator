import json

import httpx
import pytest

from automix.errors import ContentBlocked, ProviderError
from automix.lyrics.llm import OpenAICompatibleProvider, build_providers
from automix.lyrics.prompts import build_user_prompt, syllable_hint
from automix.lyrics.schemas import LyricsRequest
from automix.lyrics.service import LyricsService
from automix.settings import Settings

GOOD = "Title: Paper Planes\n\n[Verse 1]\na\nb\nc\nd\n\n[Chorus]\ne\nf\ng\nh\n"


class FakeProvider:
    def __init__(self, name, outputs):
        self.name, self.model, self.outputs, self.calls = name, f"{name}-model", list(outputs), 0

    def complete(self, system, user, *, temperature, max_tokens):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_returns_first_valid_result():
    service = LyricsService([FakeProvider("groq", [GOOD])])
    result = service.generate(LyricsRequest(prompt="paper planes"))
    assert result.title == "Paper Planes"
    assert result.provider == "groq"
    assert result.lyrics.startswith("[Verse 1]")
    assert [s.name for s in result.sections] == ["Verse 1", "Chorus"]


def test_retries_same_provider_on_bad_format_then_succeeds():
    provider = FakeProvider("groq", ["no headers at all", GOOD])
    result = LyricsService([provider]).generate(LyricsRequest(prompt="x"))
    assert provider.calls == 2 and result.provider == "groq"


def test_fails_over_to_next_provider_on_provider_error():
    first = FakeProvider("groq", [ProviderError("groq: HTTP 429")])
    second = FakeProvider("gemini", [GOOD])
    result = LyricsService([first, second]).generate(LyricsRequest(prompt="x"))
    assert result.provider == "gemini" and first.calls == 1


def test_raises_when_all_providers_fail():
    service = LyricsService([FakeProvider("groq", [ProviderError("down")])])
    with pytest.raises(ProviderError, match="All lyrics providers failed"):
        service.generate(LyricsRequest(prompt="x"))


def test_no_providers_configured():
    with pytest.raises(ProviderError) as info:
        LyricsService([]).generate(LyricsRequest(prompt="x"))
    assert info.value.code == "PROVIDER_NOT_CONFIGURED"


def test_explicit_title_wins():
    result = LyricsService([FakeProvider("groq", [GOOD])]).generate(
        LyricsRequest(prompt="x", title="My Title"))
    assert result.title == "My Title"


def test_blocks_disallowed_requests():
    with pytest.raises(ContentBlocked):
        LyricsService([FakeProvider("groq", [GOOD])]).generate(
            LyricsRequest(prompt="sexual song about a child"))


def test_user_prompt_contains_params():
    prompt = build_user_prompt(
        LyricsRequest(prompt="rainy Mumbai nights", genre="hiphop", mood="dark", bpm=150,
                      language="Hindi", structure="short"))
    assert "dark hiphop song in Hindi" in prompt
    assert "rainy Mumbai nights" in prompt
    assert "Verse 1 -> Chorus -> Verse 2 -> Chorus" in prompt
    assert "150 BPM" in prompt


def test_syllable_hint_default():
    assert "syllables" in syllable_hint(None)


def test_openai_compatible_provider_parses_response():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.headers["Authorization"] == "Bearer k"
        assert body["model"] == "m" and body["messages"][0]["role"] == "system"
        return httpx.Response(200, json={"choices": [{"message": {"content": GOOD}}]})

    provider = OpenAICompatibleProvider("groq", "https://x/v1", "m", "k",
                                        transport=httpx.MockTransport(handler))
    assert provider.complete("s", "u", temperature=0.5, max_tokens=10) == GOOD


@pytest.mark.parametrize("status", [401, 429, 500])
def test_openai_compatible_provider_maps_http_errors(status):
    provider = OpenAICompatibleProvider(
        "groq", "https://x/v1", "m", "k",
        transport=httpx.MockTransport(lambda r: httpx.Response(status, text="nope")))
    with pytest.raises(ProviderError, match=f"HTTP {status}"):
        provider.complete("s", "u", temperature=0.5, max_tokens=10)


def test_build_providers_respects_order_and_skips_missing_keys():
    settings = Settings(_env_file=None, llm_providers="gemini,groq,openrouter",
                        groq_api_key="g", gemini_api_key="m")
    assert [p.name for p in build_providers(settings)] == ["gemini", "groq"]
