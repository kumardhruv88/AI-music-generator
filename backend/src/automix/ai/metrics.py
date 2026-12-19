"""In-process AI call metrics: latency percentiles, token usage, errors and cache hits.

Kept dependency-free on purpose; the snapshot is exposed at GET /v1/metrics/ai and can be
scraped or shipped to any observability backend later.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class _Series:
    calls: int = 0
    errors: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=500))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[index], 1)


class AIMetrics:
    def __init__(self) -> None:
        self._series: dict[str, _Series] = defaultdict(_Series)
        self._lock = threading.Lock()

    def record(
        self,
        key: str,
        *,
        latency_ms: float,
        ok: bool,
        cached: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock:
            s = self._series[key]
            s.calls += 1
            s.errors += 0 if ok else 1
            s.cache_hits += 1 if cached else 0
            s.prompt_tokens += prompt_tokens
            s.completion_tokens += completion_tokens
            if not cached:
                s.latencies_ms.append(latency_ms)

    def snapshot(self) -> dict[str, dict[str, float | int | None]]:
        with self._lock:
            out: dict[str, dict[str, float | int | None]] = {}
            for key, s in sorted(self._series.items()):
                lat = list(s.latencies_ms)
                out[key] = {
                    "calls": s.calls,
                    "errors": s.errors,
                    "error_rate": round(s.errors / s.calls, 4) if s.calls else 0.0,
                    "cache_hits": s.cache_hits,
                    "prompt_tokens": s.prompt_tokens,
                    "completion_tokens": s.completion_tokens,
                    "latency_p50_ms": _percentile(lat, 50),
                    "latency_p95_ms": _percentile(lat, 95),
                }
            return out
