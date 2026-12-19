"""Ratings and insights (F12 V5.3/V5.5), plus the free Space engines behind Voice Studio."""

import json

import httpx
import pytest

from automix.audio import io as aio
from automix.separation import HFSpaceSeparator
from automix.voice.agent import RATING_WEIGHT, VoiceAgent, rating_reward
from automix.voice.conversion import ConversionSettings, HFSpaceSeedVC
from test_api import wait_for
from test_cover import ready_voice, song_bytes, submit, upload_song
from test_voices_api import H


@pytest.fixture
def studio(make_client, asr):
    return make_client(transcriber=asr, voice_ready_reference_s=8.0,
                       separation_provider="mock", voice_converter="mock")


def render(client, asr):
    voice_id = ready_voice(client, asr)
    res = submit(client, {"source_file_id": upload_song(client), "voice_id": voice_id,
                          "start_s": 0.0, "end_s": 4.0})
    job = wait_for(client, res.json()["job_id"])
    assert job["status"] == "succeeded", job
    return voice_id, job["result"]


def test_rating_teaches_the_arm_and_rerating_replaces_it(studio, asr):
    voice_id, out = render(studio, asr)
    agent: VoiceAgent = studio.app.state.services.agent
    before = agent.policy(voice_id)
    arm = out["arm"]

    res = studio.post(f"/v1/renders/{out['render_id']}/feedback", headers=H,
                      json={"rating": 5, "tags": ["natural", "great", "natural"]})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["arm"] == arm and body["tags"] == ["natural", "great"]
    after = agent.policy(voice_id)
    assert after.wins[arm] == pytest.approx(before.wins.get(arm, 0) + RATING_WEIGHT)

    studio.post(f"/v1/renders/{out['render_id']}/feedback", headers=H, json={"rating": 1})
    again = agent.policy(voice_id)
    assert again.wins[arm] == pytest.approx(before.wins.get(arm, 0), abs=1e-6)
    assert again.losses[arm] == pytest.approx(before.losses.get(arm, 0) + RATING_WEIGHT)
    assert rating_reward(3) == 0.5


def test_feedback_is_owner_only_and_validated(studio, asr):
    _, out = render(studio, asr)
    url = f"/v1/renders/{out['render_id']}/feedback"
    assert studio.post(url, headers={"X-Client-Id": "someone-else"},
                       json={"rating": 4}).status_code == 404
    assert studio.post(url, headers=H, json={"rating": 6}).status_code == 400
    assert studio.post(url, headers=H, json={"rating": 3, "tags": ["meh"]}).status_code == 400
    assert studio.post("/v1/renders/nope/feedback", headers=H,
                       json={"rating": 3}).status_code == 404


def test_insights_report_history_arms_and_suggestions(studio, asr):
    voice_id, out = render(studio, asr)
    fresh = studio.get(f"/v1/voices/{voice_id}/insights", headers=H).json()
    assert fresh["renders"] == 1 and fresh["rated"] == 0 and fresh["average_rating"] is None
    assert {a["arm"] for a in fresh["arms"]} == {"balanced", "detailed", "close-timbre",
                                                  "natural"}
    for _ in range(2):
        studio.post(f"/v1/renders/{out['render_id']}/feedback", headers=H,
                    json={"rating": 2, "tags": ["robotic"]})
    data = studio.get(f"/v1/voices/{voice_id}/insights", headers=H).json()
    assert data["rated"] == 1 and data["average_rating"] == 2
    assert data["history"][0]["rating"] == 2 and data["tags"] == {"robotic": 1}
    assert any("quiet room" in s for s in data["suggestions"])
    assert studio.get(f"/v1/voices/{voice_id}/insights",
                      headers={"X-Client-Id": "x"}).status_code == 404


def test_free_gpu_cover_sections_are_capped(make_client, asr):
    from automix.voice.studio import CoverParams
    client = make_client(transcriber=asr, voice_ready_reference_s=8.0,
                         separation_provider="mock", voice_converter="mock")
    studio_svc = client.app.state.services.studio
    studio_svc.max_cover_s = 5.0
    voice_id = ready_voice(client, asr)
    file_id = upload_song(client, song_bytes(seconds=8.0))
    res = submit(client, {"source_file_id": file_id, "voice_id": voice_id, "start_s": 0.0,
                          "end_s": 7.0})
    assert res.status_code == 422 and "5 seconds" in res.json()["detail"]
    assert CoverParams(source_file_id="a", voice_id="b").end_s is None


# ── Space engines ────────────────────────────────────────────────────────────────────────


def gradio(outputs, log):
    def handler(request: httpx.Request):
        log.append(request)
        path = request.url.path
        if path.endswith("/gradio_api/upload"):
            return httpx.Response(200, json=[f"/tmp/up/{len(log)}.flac"])
        if "/gradio_api/file=" in path:
            wav = aio.encode(aio.from_array(__import__("numpy").zeros(4410), 44100), "wav")
            return httpx.Response(200, content=wav, headers={"content-type": "audio/wav"})
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "ev"})
        return httpx.Response(200, text=f"event: complete\ndata: {json.dumps(outputs)}\n\n",
                              headers={"content-type": "text/event-stream"})
    return httpx.MockTransport(handler)


def test_seedvc_space_sends_singing_inputs():
    log = []
    vc = HFSpaceSeedVC("hf_t", transport=gradio([None, {"path": "/tmp/full.wav"}], log))
    out = vc.convert(b"src", b"ref", ConversionSettings(diffusion_steps=40, cfg_rate=0.9,
                                                        semitone_shift=-12))
    call = next(r for r in log if r.url.path.endswith("/call/predict_1"))
    data = json.loads(call.content)["data"]
    assert data[0]["path"] != data[1]["path"]
    assert data[2:] == [40.0, 1.0, 0.9, True, False, -12.0]
    assert str(call.url).startswith("https://plachta-seed-vc.hf.space/")
    assert out.similarity is None and out.provider == "hfspace-seedvc" and out.sample_rate == 44100


def test_space_separator_returns_vocals_and_other():
    log = []
    sep = HFSpaceSeparator("t", transport=gradio(
        [[{"path": "/tmp/a_vocal.wav"}, {"path": "/tmp/a_background.wav"}]], log))
    res = sep.separate(b"x", "mp3")
    assert set(res.stems) == {"vocals", "other"} and res.provider == "hfspace"
