import io
import json

import httpx
import pytest
import soundfile as sf

from automix.ai.providers import RetryableProviderError
from automix.ai.resilience import CircuitBreaker
from automix.errors import ProviderError
from automix.music.factory import build_music_providers
from automix.music.providers import (
    AceStepServerProvider,
    FalAceStepProvider,
    MockMusicProvider,
    ReplicateAceStepProvider,
)
from automix.music.router import MusicRouter
from automix.music.schemas import MusicRequest, MusicResult
from automix.settings import Settings

REQ = MusicRequest(caption="dark trap, 808", lyrics="[Instrumental]", duration=12, bpm=140,
                   key_scale="A Minor", seed=7, thinking=False)
AUDIO = b"RIFF....WAVEfake"


def noop(*_):
    pass


def test_fal_provider_full_queue_flow():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "POST":
            assert request.headers["Authorization"] == "Key fk"
            body = json.loads(request.content)
            assert body["prompt"] == "dark trap, 808" and body["lyrics"] == "[Instrumental]"
            assert body["bpm"] == 140 and body["key_scale"] == "A Minor"
            assert body["thinking"] is False and "vocal_language" not in body
            return httpx.Response(200, json={"request_id": "r1",
                                             "status_url": "https://q/status",
                                             "response_url": "https://q/result"})
        if request.url.path == "/status":
            n = sum(1 for _, u in calls if u.endswith("/status"))
            return httpx.Response(200, json={"status": "IN_PROGRESS" if n == 1 else "COMPLETED"})
        if request.url.path == "/result":
            return httpx.Response(200, json={"audio": {"url": "https://cdn/x.wav"}, "seed": 7,
                                             "bpm": 140, "duration": 12.0})
        return httpx.Response(200, content=AUDIO, headers={"content-type": "audio/wav"})

    stages = []
    result = FalAceStepProvider("fk", transport=httpx.MockTransport(handler), sleep=noop) \
        .generate(REQ, lambda p, s: stages.append(s))
    assert result.audio == AUDIO and result.ext == "wav" and result.seed == 7
    assert result.provider == "fal" and "generating" in stages


def test_fal_provider_maps_rate_limit_to_retryable():
    provider = FalAceStepProvider("fk", sleep=noop,
                                  transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    with pytest.raises(RetryableProviderError):
        provider.generate(REQ, noop)


def test_replicate_provider_polls_until_succeeded():
    state = {"polls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            assert body["version"].startswith("fishaudio/ace-step-1.5:")
            assert body["input"]["seed"] == 7
            return httpx.Response(201, json={"status": "starting",
                                             "urls": {"get": "https://api/p/1"}})
        if request.url.path == "/p/1":
            state["polls"] += 1
            done = state["polls"] > 1
            return httpx.Response(200, json={
                "status": "succeeded" if done else "processing",
                "output": ["https://files/out.flac"] if done else None,
                "urls": {"get": "https://api/p/1"}})
        assert request.headers["Authorization"] == "Bearer rt"
        return httpx.Response(200, content=AUDIO, headers={"content-type": "audio/flac"})

    result = ReplicateAceStepProvider("rt", transport=httpx.MockTransport(handler),
                                      sleep=noop).generate(REQ, noop)
    assert result.ext == "flac" and state["polls"] == 2


def test_replicate_failed_prediction_raises():
    def handler(request):
        return httpx.Response(201, json={"status": "failed", "error": "OOM", "urls": {"get": "x"}})

    with pytest.raises(ProviderError, match="failed: OOM"):
        ReplicateAceStepProvider("rt", transport=httpx.MockTransport(handler),
                                 sleep=noop).generate(REQ, noop)


def test_acestep_server_provider_parses_envelope():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/release_task":
            body = json.loads(request.content)
            assert body["audio_duration"] == 12 and body["use_random_seed"] is False
            assert request.headers["Authorization"] == "Bearer sk"
            return httpx.Response(200, json={"data": {"task_id": "t1", "status": "queued"},
                                             "code": 200})
        if request.url.path == "/query_result":
            result = [{"file": "/v1/audio?path=%2Ftmp%2Fa.wav", "status": 1,
                       "metas": {"bpm": 140, "keyscale": "A Minor", "duration": 12},
                       "seed_value": "7,8", "dit_model": "acestep-v15-turbo"}]
            return httpx.Response(200, json={"data": [{"task_id": "t1", "status": 1,
                                                       "result": json.dumps(result)}]})
        assert request.url.path == "/v1/audio"
        return httpx.Response(200, content=AUDIO, headers={"content-type": "audio/wav"})

    result = AceStepServerProvider("https://gpu.example", "sk",
                                   transport=httpx.MockTransport(handler), sleep=noop) \
        .generate(REQ, noop)
    assert (result.seed, result.bpm, result.key_scale, result.model) == \
        (7, 140, "A Minor", "acestep-v15-turbo")


def test_mock_provider_produces_valid_stereo_wav():
    result = MockMusicProvider().generate(REQ, noop)
    info = sf.info(io.BytesIO(result.audio))
    assert info.channels == 2 and abs(info.duration - 12) < 0.01


class Flaky:
    def __init__(self, name, exc=None):
        self.name, self.model, self.exc, self.calls = name, "m", exc, 0

    def generate(self, req, progress):
        self.calls += 1
        if self.exc:
            raise self.exc
        return MusicResult(audio=AUDIO, ext="wav", provider=self.name, model="m")


def test_router_fails_over_and_records_metrics():
    first, second = Flaky("fal", RetryableProviderError("down")), Flaky("replicate")
    router = MusicRouter([first, second])
    assert router.generate(REQ, noop).provider == "replicate"
    snap = router.metrics.snapshot()
    assert snap["music:fal:m"]["errors"] == 1 and snap["music:replicate:m"]["calls"] == 1


def test_router_opens_circuit():
    bad, good = Flaky("fal", ProviderError("x")), Flaky("replicate")
    router = MusicRouter([bad, good], breaker_factory=lambda: CircuitBreaker(1, 999))
    router.generate(REQ, noop)
    router.generate(REQ, noop)
    assert bad.calls == 1 and router.provider_status()["fal"] == "open"


def test_router_without_providers():
    with pytest.raises(ProviderError) as info:
        MusicRouter([]).generate(REQ, noop)
    assert info.value.code == "PROVIDER_NOT_CONFIGURED"


def test_factory_order_and_mock_only_in_local():
    s = Settings(_env_file=None, env="local", music_providers="mock,fal", fal_key="k")
    assert [p.name for p in build_music_providers(s)] == ["mock", "fal"]
    prod = Settings(_env_file=None, env="production", music_providers="mock,fal", fal_key="k")
    assert [p.name for p in build_music_providers(prod)] == ["fal"]
