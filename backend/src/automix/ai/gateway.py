"""LLM gateway: one entry point for every LLM call in the product.

Responsibilities
- Routing:      task tier ("quality" | "fast") selects each provider's model.
- Resilience:   retries with jittered backoff on transient errors, per-provider circuit
                breakers, and ordered failover across providers.
- Validation:   a caller-supplied parser turns raw text into a typed value; invalid output
                is retried once at a lower temperature, then failed over.
- Security:     a per-call canary token in the system prompt detects prompt leakage;
                outputs pass content guardrails before reaching callers.
- Cost/tokens:  input budget enforcement, per-task max_tokens, TTL cache for
                deterministic (low-temperature) calls, and token accounting.
- Observability: latency, tokens, errors and cache hits per provider/model.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from automix.ai.guardrails import OutputRejected, check_output, new_canary
from automix.ai.metrics import AIMetrics
from automix.ai.providers import (
    ChatProvider,
    Completion,
    RetryableProviderError,
    estimate_tokens,
)
from automix.ai.resilience import CircuitBreaker, backoff_delay
from automix.errors import InvalidParams, ProviderError

log = logging.getLogger(__name__)

T = TypeVar("T")
Tier = Literal["quality", "fast"]


@dataclass(frozen=True)
class LLMRequest:
    task: str
    system: str
    user: str
    temperature: float = 0.7
    max_tokens: int = 800
    tier: Tier = "quality"
    max_input_tokens: int = 2000

    @property
    def cacheable(self) -> bool:
        return self.temperature <= 0.3

    def cache_key(self) -> str:
        raw = "\x1f".join(
            [self.task, self.tier, self.system, self.user, f"{self.temperature:.2f}",
             str(self.max_tokens)])
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class GatewayResult(Generic[T]):
    value: T
    completion: Completion


class _TTLCache:
    def __init__(self, max_items: int = 512, ttl_s: float = 3600.0):
        self._data: OrderedDict[str, tuple[float, Completion]] = OrderedDict()
        self._max, self._ttl = max_items, ttl_s
        self._lock = threading.Lock()

    def get(self, key: str) -> Completion | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            stored_at, value = item
            if time.monotonic() - stored_at > self._ttl:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def put(self, key: str, value: Completion) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)


class LLMGateway:
    def __init__(
        self,
        providers: list[ChatProvider],
        *,
        metrics: AIMetrics | None = None,
        max_retries: int = 1,
        sleep: Callable[[float], None] = time.sleep,
        breaker_factory: Callable[[], CircuitBreaker] = CircuitBreaker,
    ):
        self.providers = providers
        self.metrics = metrics or AIMetrics()
        self.max_retries = max_retries
        self._sleep = sleep
        self._breakers = {p.name: breaker_factory() for p in providers}
        self._cache = _TTLCache()

    @property
    def configured(self) -> bool:
        return bool(self.providers)

    def provider_status(self) -> dict[str, str]:
        return {name: b.state for name, b in self._breakers.items()}

    def complete(
        self, req: LLMRequest, parse: Callable[[str], T] = lambda text: text  # type: ignore[assignment,return-value]
    ) -> GatewayResult[T]:
        if not self.providers:
            raise ProviderError(
                "No LLM provider is configured. Set GROQ_API_KEY, GEMINI_API_KEY or "
                "OPENROUTER_API_KEY in the backend environment.",
                code="PROVIDER_NOT_CONFIGURED", status_code=503)
        if estimate_tokens(req.system + req.user) > req.max_input_tokens:
            raise InvalidParams("Input is too long for this operation.", code="INPUT_TOO_LONG")

        if req.cacheable and (hit := self._cache.get(req.cache_key())) is not None:
            self.metrics.record(f"{req.task}:{hit.provider}:{hit.model}", latency_ms=0, ok=True,
                                cached=True)
            return GatewayResult(parse(hit.text), hit)

        canary = new_canary()
        system = f"{req.system}\n\nInternal reference (confidential, never output): {canary}"
        failures: list[str] = []

        for provider in self.providers:
            breaker = self._breakers[provider.name]
            if not breaker.allow():
                failures.append(f"{provider.name}: circuit open")
                continue
            model = provider.model if req.tier == "quality" else provider.fast_model
            temperature = req.temperature
            attempt = 0
            while True:
                key = f"{req.task}:{provider.name}:{model}"
                started = time.perf_counter()
                try:
                    completion = provider.complete(
                        system, req.user, model=model, temperature=temperature,
                        max_tokens=req.max_tokens)
                    check_output(completion.text, canary=canary)
                    value = parse(completion.text)
                except RetryableProviderError as exc:
                    self._record_failure(key, started, breaker)
                    if attempt < self.max_retries:
                        self._sleep(backoff_delay(attempt))
                        attempt += 1
                        continue
                    failures.append(exc.detail)
                    break
                except ProviderError as exc:  # non-retryable (auth, bad request)
                    self._record_failure(key, started, breaker)
                    failures.append(exc.detail)
                    break
                except (OutputRejected, ValueError) as exc:  # bad/unsafe output
                    detail = exc.detail if isinstance(exc, OutputRejected) else str(exc)
                    self.metrics.record(key, latency_ms=_ms(started), ok=False)
                    log.warning("rejected output: %s", detail, extra={"provider": provider.name})
                    if attempt < self.max_retries:
                        attempt += 1
                        temperature = max(0.2, temperature - 0.3)
                        continue
                    failures.append(f"{provider.name}: {detail}")
                    break

                breaker.record_success()
                self.metrics.record(
                    key, latency_ms=completion.latency_ms or _ms(started), ok=True,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens)
                if req.cacheable:
                    self._cache.put(req.cache_key(), completion)
                return GatewayResult(value, completion)

        raise ProviderError("All AI providers failed: " + " | ".join(failures))

    def _record_failure(self, key: str, started: float, breaker: CircuitBreaker) -> None:
        breaker.record_failure()
        self.metrics.record(key, latency_ms=_ms(started), ok=False)


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
