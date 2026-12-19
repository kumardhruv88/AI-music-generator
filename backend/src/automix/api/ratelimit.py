"""In-memory sliding-window rate limiter, keyed by (bucket, client IP).

One API instance is enough for the free tier, so in-process state is fine. With several
instances this would move to Redis/Upstash behind the same interface.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request

from automix.errors import RateLimited

_MAX_KEYS = 10_000


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, bucket: str, key: str, limit: int, window_s: float = 3600.0) -> None:
        """Record one request or raise RateLimited (with retry_after seconds)."""
        if limit <= 0:
            return
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault((bucket, key), deque())
            while hits and hits[0] <= now - window_s:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(1, math.ceil(hits[0] + window_s - now))
                exc = RateLimited(
                    f"Rate limit reached for {bucket}: {limit} requests per "
                    f"{int(window_s // 60)} min. Try again in {retry_after} s."
                )
                exc.retry_after = retry_after  # type: ignore[attr-defined]
                raise exc
            hits.append(now)
            if len(self._hits) > _MAX_KEYS:
                self._evict(now, window_s)

    def _evict(self, now: float, window_s: float) -> None:
        for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - window_s]:
            del self._hits[k]


def client_ip(request: Request, trusted_proxy_hops: int) -> str:
    """Client address, honouring X-Forwarded-For only for the configured number of proxies.

    Each trusted proxy appends the address it saw, so the real client is the entry
    `trusted_proxy_hops` from the right; anything further left is client-controlled.
    """
    if trusted_proxy_hops > 0:
        forwarded = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")]
        forwarded = [p for p in forwarded if p]
        if len(forwarded) >= trusted_proxy_hops:
            return forwarded[-trusted_proxy_hops]
    return request.client.host if request.client else "unknown"
