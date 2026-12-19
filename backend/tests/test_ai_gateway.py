import json

import httpx
import pytest

from automix.ai.gateway import LLMGateway, LLMRequest
from automix.ai.metrics import AIMetrics
from automix.ai.providers import (
    Completion,
    OpenAICompatibleProvider,
    RetryableProviderError,
    build_providers,
)
from automix.ai.resilience import CircuitBreaker, backoff_delay
from automix.errors import InvalidParams, ProviderError
from automix.settings import Settings


class Scripted:
    def __init__(self, name, outputs):
        self.name, self.model, self.fast_model = name, "big", "small"
        self.outputs, self.models = list(outputs), []

    def complete(self, system, user, *, model, temperature, max_tokens):
        self.models.append(model)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return Completion(out, self.name, model, prompt_tokens=10, completion_tokens=5,
                          latency_ms=12.0)


def gateway(*providers, **kw):
    return LLMGateway(list(providers), sleep=lambda s: None, **kw)


def test_fast_tier_uses_fast_model():
    p = Scripted("groq", ["ok"])
    gateway(p).complete(LLMRequest(task="caption", system="s", user="u", tier="fast"))
    assert p.models == ["small"]


def test_low_temperature_requests_are_cached():
    p = Scripted("groq", ["first"])
    gw = gateway(p)
    req = LLMRequest(task="caption", system="s", user="u", temperature=0.2)
    assert gw.complete(req).value == "first"
    assert gw.complete(req).value == "first"  # served from cache, provider not called again
    assert len(p.models) == 1
    series = gw.metrics.snapshot()
    assert list(series) == ["caption:groq:big"]  # hits and misses share one series
    assert series["caption:groq:big"]["cache_hits"] == 1


def test_high_temperature_requests_are_not_cached():
    p = Scripted("groq", ["a", "b"])
    gw = gateway(p)
    req = LLMRequest(task="lyrics", system="s", user="u", temperature=0.9)
    assert [gw.complete(req).value, gw.complete(req).value] == ["a", "b"]


def test_input_budget_enforced():
    with pytest.raises(InvalidParams) as info:
        gateway(Scripted("groq", [])).complete(
            LLMRequest(task="t", system="s", user="x" * 10_000, max_input_tokens=100))
    assert info.value.code == "INPUT_TOO_LONG"


def test_circuit_breaker_skips_failing_provider():
    clock = [0.0]
    bad = Scripted("groq", [RetryableProviderError("down")] * 10)
    good = Scripted("gemini", ["ok"] * 10)
    gw = gateway(bad, good, max_retries=0,
                 breaker_factory=lambda: CircuitBreaker(2, 60, clock=lambda: clock[0]))
    req = LLMRequest(task="t", system="s", user="u")
    for _ in range(3):
        assert gw.complete(req).value == "ok"
    assert len(bad.models) == 2  # opened after 2 failures, third call skipped it
    assert gw.provider_status()["groq"] == "open"
    clock[0] = 61
    assert gw.provider_status()["groq"] == "half-open"


def test_metrics_track_tokens_and_errors():
    gw = gateway(Scripted("groq", [RetryableProviderError("x"), "ok"]))
    gw.complete(LLMRequest(task="t", system="s", user="u"))
    snap = gw.metrics.snapshot()["t:groq:big"]
    assert snap["calls"] == 2 and snap["errors"] == 1
    assert snap["prompt_tokens"] == 10 and snap["completion_tokens"] == 5


def test_all_failed_message_lists_providers():
    with pytest.raises(ProviderError, match=r"All AI providers failed: bad key"):
        gateway(Scripted("groq", [ProviderError("bad key")])).complete(
            LLMRequest(task="t", system="s", user="u"))


def test_breaker_half_open_failure_reopens():
    clock = [0.0]
    b = CircuitBreaker(1, 10, clock=lambda: clock[0])
    b.record_failure()
    assert b.state == "open"
    clock[0] = 11
    assert b.allow()
    b.record_failure()
    assert b.state == "open"
    clock[0] = 22
    b.record_success()
    assert b.state == "closed"


def test_backoff_is_bounded():
    assert all(0 <= backoff_delay(a, 0.5, 2.0) <= 2.0 for a in range(10))


def test_metrics_percentiles():
    m = AIMetrics()
    for v in range(1, 101):
        m.record("k", latency_ms=float(v), ok=True)
    snap = m.snapshot()["k"]
    assert snap["latency_p50_ms"] in (50.0, 51.0) and snap["latency_p95_ms"] in (95.0, 96.0)


def test_openai_compatible_provider_parses_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.headers["Authorization"] == "Bearer k"
        assert body["model"] == "m"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

    p = OpenAICompatibleProvider("groq", "https://x/v1", "m", "f", "k",
                                 transport=httpx.MockTransport(handler))
    c = p.complete("s", "u", model="m", temperature=0.5, max_tokens=10)
    assert (c.text, c.prompt_tokens, c.completion_tokens) == ("hi", 7, 3)


@pytest.mark.parametrize(("status", "retryable"), [(429, True), (503, True), (401, False)])
def test_openai_compatible_provider_error_classes(status, retryable):
    p = OpenAICompatibleProvider("groq", "https://x/v1", "m", "f", "k",
                                 transport=httpx.MockTransport(lambda r: httpx.Response(status)))
    with pytest.raises(ProviderError) as info:
        p.complete("s", "u", model="m", temperature=0.5, max_tokens=10)
    assert isinstance(info.value, RetryableProviderError) is retryable


def test_build_providers_respects_order_and_skips_missing_keys():
    settings = Settings(_env_file=None, llm_providers="gemini,groq,openrouter",
                        groq_api_key="g", gemini_api_key="m")
    assert [p.name for p in build_providers(settings)] == ["gemini", "groq"]


@pytest.mark.parametrize(("model", "expect_effort"), [("openai/gpt-oss-120b", True),
                                                      ("llama-3.1-8b-instant", False)])
def test_reasoning_effort_only_sent_to_reasoning_models(model, expect_effort):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    p = OpenAICompatibleProvider("groq", "https://x/v1", model, model, "k",
                                 transport=httpx.MockTransport(handler), reasoning_effort="low")
    p.complete("s", "u", model=model, temperature=0.5, max_tokens=100)
    assert ("reasoning_effort" in seen) is expect_effort
    # hidden reasoning gets its own budget so the visible answer isn't truncated
    assert seen["max_tokens"] == (100 + p.reasoning_token_headroom if expect_effort else 100)
