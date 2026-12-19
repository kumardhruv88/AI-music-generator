"""The self-improving voice agent (F12): picks conversion settings per voice and learns.

Policy: Thompson sampling over a few preset "arms". Each voice keeps a Beta posterior per arm
in VoiceProfile.policy; new voices start from a global prior pooled (and capped) from every
other voice, so the agent's cold start improves as the product is used.

Rewards are fractional Beta updates (alpha += w*r, beta += w*(1-r)) split across two signals
that arrive at different times, adding up to reward = 0.7*rating + 0.3*SECS:
  - at render time:  w = 0.3, r = speaker similarity (SECS) mapped to 0..1
  - on user feedback: w = 0.7, r = (rating - 1) / 4

Evaluate-and-retry: if the first render's similarity is below the threshold, try once more with
the next arm in the sampled order and keep the better render (cost is bounded at 2 calls).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from automix.db import Database
from automix.errors import AppError
from automix.models import VoiceProfile
from automix.voice.conversion import ConversionResult, ConversionSettings, VoiceConverter

ProgressFn = Callable[[float, str], None]

ARMS: dict[str, ConversionSettings] = {
    "balanced": ConversionSettings(diffusion_steps=30, cfg_rate=0.7),
    "detailed": ConversionSettings(diffusion_steps=50, cfg_rate=0.7),
    "close-timbre": ConversionSettings(diffusion_steps=40, cfg_rate=0.9),
    "natural": ConversionSettings(diffusion_steps=40, cfg_rate=0.5),
}
SECS_WEIGHT = 0.3
RATING_WEIGHT = 0.7
PRIOR_CAP = 4.0  # the pooled prior never counts for more than 4 renders per arm
SECS_FLOOR, SECS_CEIL = 0.5, 0.85  # Resemblyzer cosine: ~0.6 separates same/different speakers


def secs_reward(similarity: float) -> float:
    return float(np.clip((similarity - SECS_FLOOR) / (SECS_CEIL - SECS_FLOOR), 0.0, 1.0))


def rating_reward(rating: int) -> float:
    return (min(5, max(1, rating)) - 1) / 4


@dataclass
class Policy:
    """Pseudo-counts of successes/failures per arm on top of Beta(1, 1)."""

    wins: dict[str, float] = field(default_factory=dict)
    losses: dict[str, float] = field(default_factory=dict)
    renders: int = 0

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> Policy:
        arms = (data or {}).get("arms") or {}
        return cls(wins={a: float(v[0]) for a, v in arms.items() if a in ARMS},
                   losses={a: float(v[1]) for a, v in arms.items() if a in ARMS},
                   renders=int((data or {}).get("renders", 0)))

    def to_json(self) -> dict[str, Any]:
        arms = {a: [round(self.wins.get(a, 0.0), 6), round(self.losses.get(a, 0.0), 6)]
                for a in ARMS if a in self.wins or a in self.losses}
        return {"arms": arms, "renders": self.renders}

    def update(self, arm: str, reward: float, weight: float) -> None:
        reward = float(np.clip(reward, 0.0, 1.0))
        self.wins[arm] = self.wins.get(arm, 0.0) + weight * reward
        self.losses[arm] = self.losses.get(arm, 0.0) + weight * (1.0 - reward)

    def beta(self, arm: str, prior: Policy | None = None) -> tuple[float, float]:
        a = 1.0 + self.wins.get(arm, 0.0) + (prior.wins.get(arm, 0.0) if prior else 0.0)
        b = 1.0 + self.losses.get(arm, 0.0) + (prior.losses.get(arm, 0.0) if prior else 0.0)
        return a, b

    def mean(self, arm: str, prior: Policy | None = None) -> float:
        a, b = self.beta(arm, prior)
        return a / (a + b)

    def rank(self, rng: np.random.Generator, prior: Policy | None = None) -> list[str]:
        """One Thompson draw per arm, best first."""
        draws = {arm: rng.beta(*self.beta(arm, prior)) for arm in ARMS}
        return sorted(draws, key=draws.__getitem__, reverse=True)

    def best(self, prior: Policy | None = None) -> str:
        return max(ARMS, key=lambda arm: self.mean(arm, prior))


def pooled_prior(policies: list[Policy], cap: float = PRIOR_CAP) -> Policy:
    """Sum every voice's evidence per arm, then shrink it so it counts for <= `cap` renders."""
    prior = Policy()
    for p in policies:
        for arm in ARMS:
            prior.wins[arm] = prior.wins.get(arm, 0.0) + p.wins.get(arm, 0.0)
            prior.losses[arm] = prior.losses.get(arm, 0.0) + p.losses.get(arm, 0.0)
    for arm in ARMS:
        total = prior.wins.get(arm, 0.0) + prior.losses.get(arm, 0.0)
        if total > cap:
            scale = cap / total
            prior.wins[arm] *= scale
            prior.losses[arm] *= scale
    return prior


@dataclass
class Attempt:
    arm: str
    similarity: float | None


@dataclass
class AgentOutcome:
    result: ConversionResult
    arm: str
    settings: ConversionSettings
    attempts: list[Attempt]

    @property
    def similarity(self) -> float | None:
        return self.result.similarity


def _noop(_p: float, _s: str) -> None:
    return None


class VoiceAgent:
    def __init__(self, db: Database, converter: VoiceConverter | None, *,
                 similarity_threshold: float = 0.6, max_attempts: int = 2,
                 rng: np.random.Generator | None = None):
        self.db = db
        self.converter = converter
        self.threshold = similarity_threshold
        self.max_attempts = max(1, max_attempts)
        self.rng = rng or np.random.default_rng()

    # ── learning ────────────────────────────────────────────────────────────
    def policy(self, profile_id: str) -> Policy:
        with self.db.session() as s:
            profile = s.get(VoiceProfile, profile_id)
            return Policy.from_json(profile.policy if profile else None)

    def prior(self, exclude: str | None = None) -> Policy:
        with self.db.session() as s:
            rows = s.query(VoiceProfile.id, VoiceProfile.policy).all()
        return pooled_prior([Policy.from_json(p) for pid, p in rows if pid != exclude])

    def learn(self, profile_id: str, arm: str, reward: float, weight: float, *,
              count_render: bool = False) -> None:
        if arm not in ARMS:
            return
        with self.db.session() as s:
            profile = s.get(VoiceProfile, profile_id)
            if profile is None:
                return
            policy = Policy.from_json(profile.policy)
            policy.update(arm, reward, weight)
            policy.renders += int(count_render)
            profile.policy = policy.to_json()  # reassign: JSON columns don't track mutation

    # ── acting ──────────────────────────────────────────────────────────────
    def convert(self, profile_id: str, source: bytes, reference: bytes, *,
                semitone_shift: int = 0, progress: ProgressFn = _noop) -> AgentOutcome:
        if self.converter is None:
            raise AppError("Voice conversion is not configured on this server.",
                           code="PROVIDER_NOT_CONFIGURED", status_code=503)
        ranked = self.policy(profile_id).rank(self.rng, self.prior(exclude=profile_id))
        attempts: list[Attempt] = []
        best: AgentOutcome | None = None
        for i, arm in enumerate(ranked[:self.max_attempts]):
            settings = replace(ARMS[arm], semitone_shift=semitone_shift)
            stage = "converting voice" if i == 0 else f"retrying with '{arm}' settings"
            result = self.converter.convert(
                source, reference, settings,
                lambda p, _s, i=i, stage=stage: progress((i + p) / self.max_attempts, stage))
            attempts.append(Attempt(arm, result.similarity))
            if result.similarity is not None:
                self.learn(profile_id, arm, secs_reward(result.similarity), SECS_WEIGHT,
                           count_render=(i == 0))
            outcome = AgentOutcome(result, arm, settings, attempts)
            if best is None or (result.similarity or 0) > (best.similarity or 0):
                best = outcome
            if result.similarity is None or result.similarity >= self.threshold:
                break
        assert best is not None
        best.attempts = attempts
        return best
