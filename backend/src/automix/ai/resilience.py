"""Resilience primitives shared by the LLM gateway and the music-provider router."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable


class CircuitBreaker:
    """Stops calling a provider after repeated failures, then probes again after a cooldown.

    closed  --N consecutive failures-->  open  --cooldown elapsed-->  half-open (1 trial call)
    half-open --success--> closed;  half-open --failure--> open
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state_unlocked()

    def _state_unlocked(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.cooldown_s:
            return "half-open"
        return "open"

    def allow(self) -> bool:
        with self._lock:
            return self._state_unlocked() != "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._state_unlocked() == "half-open" or self._failures >= self.failure_threshold:
                self._opened_at = self._clock()


def backoff_delay(attempt: int, base_s: float = 0.5, cap_s: float = 8.0) -> float:
    """Exponential backoff with full jitter (attempt starts at 0)."""
    return random.uniform(0, min(cap_s, base_s * (2**attempt)))
