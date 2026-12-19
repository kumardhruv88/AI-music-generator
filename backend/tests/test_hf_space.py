import base64
import json

import httpx
import pytest

from automix.ai.providers import RetryableProviderError
from automix.errors import ProviderError
from automix.music.providers import HFSpaceAceStepProvider
from automix.music.schemas import MusicRequest
from automix.remote import SpaceQuotaExceeded, decode_data_url, space_host

WAV_URL = "data:audio/wav;base64," + base64.b64encode(b"RIFFfake").decode()


def space(event="complete", payload=None, log=None):
    def handler(request: httpx.Request):
        if log is not None:
            log.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "e1"})
        body = payload if payload is not None else json.dumps([WAV_URL])
        sse = f"event: heartbeat\ndata: null\n\nevent: {event}\ndata: {body}\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
    return httpx.MockTransport(handler)


def req(**kw):
    return MusicRequest(caption="lofi hip hop, rhodes", lyrics="[Instrumental]", duration=15,
                        **kw)


def test_space_host():
    assert space_host("victor/ace-step-jam") == "https://victor-ace-step-jam.hf.space"
    assert space_host("ACE-Music/Ace-Step-v1.5") == "https://ace-music-ace-step-v1-5.hf.space"
    assert space_host("https://x.hf.space/") == "https://x.hf.space"


def test_decode_data_url():
    assert decode_data_url(WAV_URL) == (b"RIFFfake", "wav")
    with pytest.raises(ProviderError):
        decode_data_url("https://not-a-data-url")


def test_provider_sends_ordered_inputs_and_token():
    log = []
    p = HFSpaceAceStepProvider("hf_tok", transport=space(log=log))
    out = p.generate(req(bpm=85, seed=42, inference_steps=12), lambda f, s: None)
    sent = json.loads(log[0].content)["data"]
    assert str(log[0].url) == "https://victor-ace-step-jam.hf.space/gradio_api/call/generate"
    assert log[0].headers["authorization"] == "Bearer hf_tok"
    assert sent == ["lofi hip hop, rhodes, 85 BPM", "[Instrumental]", 15.0, 12, 7.0, 42, "", 0.8]
    assert str(log[1].url).endswith("/gradio_api/call/generate/e1")
    assert out.audio == b"RIFFfake" and out.ext == "wav" and out.provider == "hfspace"


def test_random_seed_and_no_token():
    log = []
    HFSpaceAceStepProvider(None, transport=space(log=log)).generate(req(), lambda f, s: None)
    assert json.loads(log[0].content)["data"][5] == -1
    assert "authorization" not in log[0].headers


def test_quota_error_is_retryable_and_specific():
    p = HFSpaceAceStepProvider("t", transport=space(
        "error", '"You have exceeded your GPU quota (300s left). Try again in 3:12:00"'))
    with pytest.raises(SpaceQuotaExceeded):
        p.generate(req(), lambda f, s: None)


def test_hidden_space_error_is_retryable():
    with pytest.raises(RetryableProviderError):
        HFSpaceAceStepProvider("t", transport=space("error", "null")).generate(
            req(), lambda f, s: None)


def test_garbage_output_is_provider_error():
    with pytest.raises(ProviderError):
        HFSpaceAceStepProvider("t", transport=space(payload='["not a data url"]')).generate(
            req(), lambda f, s: None)


def test_used_up_token_quota_retries_anonymously():
    """With the account's daily GPU minutes gone the Space hides the error; the anonymous
    allowance is separate, so the second call goes without the token."""
    calls = []

    def handler(request: httpx.Request):
        if request.method == "POST":
            calls.append("authorization" in request.headers)
            return httpx.Response(200, json={"event_id": f"e{len(calls)}"})
        authed = calls[-1]
        event, body = ("error", "null") if authed else ("complete", json.dumps([WAV_URL]))
        return httpx.Response(200, text=f"event: {event}\ndata: {body}\n\n",
                              headers={"content-type": "text/event-stream"})

    p = HFSpaceAceStepProvider("t", transport=httpx.MockTransport(handler))
    out = p.generate(req(), lambda f, s: None)
    assert calls == [True, False] and out.audio == b"RIFFfake"
