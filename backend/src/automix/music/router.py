"""Ordered failover across music providers with circuit breakers and metrics."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from automix.ai.metrics import AIMetrics
from automix.ai.providers import RetryableProviderError
from automix.ai.resilience import CircuitBreaker
from automix.errors import ProviderError
from automix.music.providers import MusicProvider, ProgressFn
from automix.music.schemas import MusicRequest, MusicResult

log = logging.getLogger(__name__)


class MusicRouter:
    def __init__(
        self,
        providers: list[MusicProvider],
        *,
        metrics: AIMetrics | None = None,
        breaker_factory: Callable[[], CircuitBreaker] = lambda: CircuitBreaker(3, 120),
    ):
        self.providers = providers
        self.metrics = metrics or AIMetrics()
        self._breakers = {p.name: breaker_factory() for p in providers}

    @property
    def configured(self) -> bool:
        return bool(self.providers)

    def provider_status(self) -> dict[str, str]:
        return {name: b.state for name, b in self._breakers.items()}

    def generate(self, req: MusicRequest, progress: ProgressFn) -> MusicResult:
        if not self.providers:
            raise ProviderError(
                "No music provider is configured. Set FAL_KEY, REPLICATE_API_TOKEN or "
                "AUTOMIX_ACESTEP_BASE_URL (or AUTOMIX_MUSIC_PROVIDERS=mock for local dev).",
                code="PROVIDER_NOT_CONFIGURED", status_code=503)
        failures: list[str] = []
        for provider in self.providers:
            breaker = self._breakers[provider.name]
            if not breaker.allow():
                failures.append(f"{provider.name}: circuit open")
                continue
            started = time.perf_counter()
            key = f"music:{provider.name}:{provider.model}"
            try:
                result = provider.generate(req, progress)
            except RetryableProviderError as exc:  # transient: try the next provider
                breaker.record_failure()
                self.metrics.record(key, latency_ms=_ms(started), ok=False)
                log.warning("music provider failed: %s", exc.detail,
                            extra={"provider": provider.name})
                failures.append(exc.detail)
                continue
            except ProviderError as exc:
                # Rejected input or failed generation: another provider may still succeed.
                breaker.record_failure()
                self.metrics.record(key, latency_ms=_ms(started), ok=False)
                failures.append(exc.detail)
                continue
            breaker.record_success()
            self.metrics.record(key, latency_ms=_ms(started), ok=True)
            return result
        raise ProviderError("All music providers failed: " + " | ".join(failures))


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
