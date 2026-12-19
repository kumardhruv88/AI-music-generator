import base64
import json

import httpx
import numpy as np
import pytest

from automix.ai.providers import RetryableProviderError
from automix.audio import io as aio
from automix.audio.features import pitch_track, prepare
from automix.errors import ProviderError
from automix.voice.conversion import ConversionSettings, MockConverter, ModalSeedVC

SR = 44100


def tone(freq=220.0, seconds=1.5):
    t = np.arange(int(seconds * SR)) / SR
    return aio.encode(aio.from_array(0.3 * np.sin(2 * np.pi * freq * t), SR), "wav")


def modal_transport(log, *, pending=2, result=None, result_status=200):
    state = {"left": pending}

    def handler(request: httpx.Request):
        log.append(request)
        if request.method == "POST":
            return httpx.Response(202, json={"call_id": "fc-1"})
        if state["left"]:
            state["left"] -= 1
            return httpx.Response(202, json={"status": "pending"})
        return httpx.Response(result_status, json=result if result is not None else {
            "audio_b64": base64.b64encode(b"RIFFwav").decode(), "sample_rate": 44100,
            "similarity": 0.81, "model": "seed-vc-svc-44k"})
    return httpx.MockTransport(handler)


def test_settings_are_validated():
    with pytest.raises(ValueError):
        ConversionSettings(diffusion_steps=500)
    with pytest.raises(ValueError):
        ConversionSettings(semitone_shift=30)
    with pytest.raises(ValueError):
        ConversionSettings(cfg_rate=1.5)


def test_modal_submits_audio_and_polls_until_done():
    log, seen = [], []
    vc = ModalSeedVC("https://me--seed-vc.modal.run/", "tok", transport=modal_transport(log),
                     sleep=lambda s: None)
    out = vc.convert(b"src", b"ref", ConversionSettings(semitone_shift=-12),
                     lambda p, s: seen.append(p))
    body = json.loads(log[0].content)
    assert str(log[0].url) == "https://me--seed-vc.modal.run/convert"
    assert log[0].headers["authorization"] == "Bearer tok"
    assert base64.b64decode(body["source_b64"]) == b"src"
    assert base64.b64decode(body["reference_b64"]) == b"ref"
    assert body["settings"]["semitone_shift"] == -12
    assert str(log[-1].url) == "https://me--seed-vc.modal.run/result/fc-1"
    assert len(log) == 4  # submit + 2 pending + done
    assert out.audio == b"RIFFwav" and out.similarity == pytest.approx(0.81)
    assert seen == sorted(seen)


def test_modal_bad_payload_is_provider_error():
    vc = ModalSeedVC("https://x", "t", transport=modal_transport([], pending=0,
                     result={"sample_rate": 1}), sleep=lambda s: None)
    with pytest.raises(ProviderError):
        vc.convert(b"s", b"r", ConversionSettings())


def test_modal_gpu_failure_is_retryable():
    vc = ModalSeedVC("https://x", "t", transport=modal_transport([], pending=0,
                     result_status=500), sleep=lambda s: None)
    with pytest.raises(RetryableProviderError):
        vc.convert(b"s", b"r", ConversionSettings())


def test_modal_wrong_token_is_fatal():
    def handler(request):
        return httpx.Response(401, json={"detail": "bad token"})
    vc = ModalSeedVC("https://x", "t", transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError, match="401"):
        vc.convert(b"s", b"r", ConversionSettings())


def test_modal_times_out():
    vc = ModalSeedVC("https://x", "t", timeout_s=-1, transport=modal_transport([], pending=99),
                     sleep=lambda s: None)
    with pytest.raises(RetryableProviderError, match="timed out"):
        vc.convert(b"s", b"r", ConversionSettings())


def test_mock_applies_semitone_shift_and_keeps_length():
    src = tone(220.0)
    out = MockConverter().convert(src, b"", ConversionSettings(semitone_shift=12))
    audio = aio.decode(out.audio)
    assert audio.frames == aio.decode(src).frames
    f0 = pitch_track(prepare(aio.trim(audio, 0, 0.6))).median_f0()  # shifted part, no pad
    assert f0 == pytest.approx(440.0, rel=0.02)
    assert out.similarity == 0.75


def test_build_converter_from_settings():
    from automix.container import build_converter
    from automix.settings import Settings

    def make(**kw):
        return build_converter(Settings(_env_file=None, **kw))

    assert make() is None
    assert make(hf_token="hf", env="test") is None  # never calls a Space from tests
    assert make(hf_token="hf", env="production").name == "hfspace-seedvc"
    assert make(voice_converter="modal", seedvc_url="https://x") is None  # token required too
    assert isinstance(make(voice_converter="modal", seedvc_url="https://x", seedvc_token="t"),
                      ModalSeedVC)
    assert isinstance(make(voice_converter="mock", env="test"), MockConverter)
    assert make(voice_converter="mock", env="production") is None
