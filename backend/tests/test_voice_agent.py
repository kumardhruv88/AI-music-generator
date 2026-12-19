from dataclasses import dataclass, field

import numpy as np
import pytest

from automix.db import Database
from automix.models import VoiceProfile
from automix.voice.agent import (
    ARMS,
    SECS_WEIGHT,
    Policy,
    VoiceAgent,
    pooled_prior,
    rating_reward,
    secs_reward,
)
from automix.voice.conversion import ConversionResult


@dataclass
class ArmConverter:
    """Similarity depends on the cfg rate, so each arm has a known quality."""

    by_cfg: dict[float, float]
    calls: list = field(default_factory=list)
    name: str = "stub"
    model: str = "stub"

    def convert(self, source, reference, settings, progress):
        self.calls.append(settings)
        progress(1.0, "done")
        return ConversionResult(b"wav", 44100, self.by_cfg.get(settings.cfg_rate),
                                self.name, self.model)


@pytest.fixture
def db(tmp_path):
    database = Database(f"sqlite:///{tmp_path / 'a.sqlite'}")
    database.create_all()
    return database


def add_voice(db, policy=None):
    with db.session() as s:
        profile = VoiceProfile(name="me", client_id="c", policy=policy or {})
        s.add(profile)
        s.flush()
        return profile.id


def test_rewards_are_normalised():
    assert secs_reward(0.4) == 0 and secs_reward(0.95) == 1
    assert secs_reward(0.675) == pytest.approx(0.5)
    assert rating_reward(1) == 0 and rating_reward(5) == 1 and rating_reward(9) == 1


def test_policy_json_round_trip_ignores_unknown_arms():
    p = Policy()
    p.update("detailed", 0.75, 1.0)
    p.renders = 3
    data = p.to_json()
    data["arms"]["retired-arm"] = [5, 5]
    back = Policy.from_json(data)
    assert back.to_json() == p.to_json()
    assert back.mean("detailed") == pytest.approx(1.75 / 3)


def test_thompson_sampling_converges_on_the_best_arm():
    truth = {"balanced": 0.45, "detailed": 0.55, "close-timbre": 0.8, "natural": 0.3}
    rng = np.random.default_rng(7)
    policy, picks = Policy(), []
    for _ in range(300):
        arm = policy.rank(rng)[0]
        picks.append(arm)
        policy.update(arm, float(rng.random() < truth[arm]), 1.0)
    late = picks[-100:]
    assert late.count("close-timbre") >= 80
    assert policy.best() == "close-timbre"


def test_pooled_prior_is_capped():
    heavy = Policy(wins={"natural": 90.0}, losses={"natural": 10.0})
    prior = pooled_prior([heavy, Policy(wins={"natural": 10.0})])
    total = prior.wins["natural"] + prior.losses["natural"]
    assert total == pytest.approx(4.0)
    assert prior.wins["natural"] / total == pytest.approx(100 / 110)


def test_new_voice_inherits_the_global_prior(db):
    for _ in range(3):
        add_voice(db, Policy(wins={"natural": 40.0}, losses={"balanced": 40.0}).to_json())
    fresh = add_voice(db)
    agent = VoiceAgent(db, None)
    prior = agent.prior(exclude=fresh)
    assert agent.policy(fresh).best(prior) == "natural"


def test_good_first_render_is_not_retried(db):
    vid = add_voice(db)
    conv = ArmConverter({s.cfg_rate: 0.8 for s in ARMS.values()})
    out = VoiceAgent(db, conv, rng=np.random.default_rng(1)).convert(vid, b"s", b"r",
                                                                     semitone_shift=-12)
    assert len(conv.calls) == 1 and len(out.attempts) == 1
    assert out.settings.semitone_shift == -12
    policy = VoiceAgent(db, None).policy(vid)
    assert policy.renders == 1
    assert policy.wins[out.arm] == pytest.approx(SECS_WEIGHT * secs_reward(0.8), abs=1e-5)


def test_low_similarity_retries_once_and_keeps_the_better_render(db):
    vid = add_voice(db)
    conv = ArmConverter({0.7: 0.3, 0.9: 0.55, 0.5: 0.4})
    seen = []
    out = VoiceAgent(db, conv, rng=np.random.default_rng(3), max_attempts=2).convert(
        vid, b"s", b"r", progress=lambda p, s: seen.append(p))
    assert len(conv.calls) == 2  # bounded cost even though both are below threshold
    assert out.similarity == max(a.similarity for a in out.attempts)
    assert len({a.arm for a in out.attempts}) == 2
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0)
    assert VoiceAgent(db, None).policy(vid).renders == 1


def test_converter_without_similarity_does_not_learn(db):
    vid = add_voice(db)
    conv = ArmConverter({})
    VoiceAgent(db, conv).convert(vid, b"s", b"r")
    assert len(conv.calls) == 1
    assert VoiceAgent(db, None).policy(vid).to_json() == {"arms": {}, "renders": 0}


def test_unconfigured_converter_is_503(db):
    from automix.errors import AppError
    with pytest.raises(AppError) as exc:
        VoiceAgent(db, None).convert(add_voice(db), b"s", b"r")
    assert exc.value.status_code == 503
