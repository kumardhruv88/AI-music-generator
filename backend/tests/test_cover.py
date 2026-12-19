"""End-to-end AI cover on the mock engines: enrol a voice, upload a song, render a cover."""

import numpy as np
import pytest

from automix.audio import io as aio
from automix.voice.studio import CoverParams
from test_api import wait_for
from test_voices_api import H, add, consent, create, take

SR = 44100


def song_bytes(seconds=8.0, vocal_hz=440.0):
    t = np.arange(int(seconds * SR)) / SR
    vocal = 0.25 * np.sin(2 * np.pi * vocal_hz * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    bass = 0.25 * np.sin(2 * np.pi * 70 * t)
    hats = 0.05 * np.sin(2 * np.pi * 6000 * t)
    x = vocal + bass + hats
    return aio.encode(aio.from_array(np.stack([x, x], 1), SR), "wav")


@pytest.fixture
def studio(make_client, asr):
    return make_client(transcriber=asr, voice_ready_reference_s=8.0,
                       separation_provider="mock", voice_converter="mock")


def ready_voice(client, asr, f0=220.0):
    voice = create(client)
    assert consent(client, asr, voice).json()["check"]["verified"]
    res = add(client, voice["voice_id"], take(12.0, f0=f0))
    assert res.json()["voice"]["status"] == "ready", res.text
    return voice["voice_id"]


def upload_song(client, data=None, headers=H):
    res = client.post("/v1/files", headers=headers,
                      files={"file": ("song.wav", data or song_bytes(), "audio/wav")})
    assert res.status_code == 201, res.text
    return res.json()["file_id"]


def submit(client, params, headers=H):
    return client.post("/v1/jobs", json={"type": "cover", "params": params}, headers=headers)


def test_cover_end_to_end(studio, asr):
    voice_id = ready_voice(studio, asr, f0=220.0)
    file_id = upload_song(studio)
    res = submit(studio, {"source_file_id": file_id, "voice_id": voice_id, "start_s": 1.0,
                          "end_s": 6.0, "song": {"title": "Hum Tere Bin", "artist": "X"}})
    assert res.status_code == 202, res.text
    job = wait_for(studio, res.json()["job_id"])
    assert job["status"] == "succeeded", job
    out = job["result"]

    assert out["duration"] == pytest.approx(5.0, abs=0.1)
    assert out["pitch_shift"] == -12  # 220 Hz singer vs 440 Hz original vocal
    assert out["similarity"] == pytest.approx(0.75) and out["attempts"] == 1
    assert out["arm"] in {"balanced", "detailed", "close-timbre", "natural"}
    assert out["song"]["title"] == "Hum Tere Bin"
    for file_id in (out["output_file_id"], *out["stems"].values()):
        assert studio.get(f"/v1/files/{file_id}/download").status_code == 200
    mix = studio.get(out["output_url"].split("testserver")[-1])
    assert mix.status_code == 200 and len(mix.content) > 1000


def test_second_render_reuses_cached_stems(studio, asr):
    services = studio.app.state.services
    calls = []
    real = services.separation.separator.separate
    services.separation.separator.separate = lambda *a, **k: calls.append(1) or real(*a, **k)
    voice_id = ready_voice(studio, asr)
    file_id = upload_song(studio)
    for gain in (0, -6):
        res = submit(studio, {"source_file_id": file_id, "voice_id": voice_id, "end_s": 4.0,
                              "vocal_gain_db": gain, "pitch_shift": 0})
        assert wait_for(studio, res.json()["job_id"])["status"] == "succeeded"
    assert len(calls) == 1


def test_cover_rejects_at_submit_time(studio, asr):
    voice_id = ready_voice(studio, asr)
    file_id = upload_song(studio)
    other = {"X-Client-Id": "someone-else"}
    # someone else's voice / someone else's upload look missing
    assert submit(studio, {"source_file_id": file_id, "voice_id": voice_id},
                  headers=other).status_code == 404
    their_file = upload_song(studio, headers=other)
    res = submit(studio, {"source_file_id": their_file, "voice_id": voice_id})
    assert res.status_code == 404 and res.json()["code"] == "FILE_NOT_FOUND"
    # a section past the end of the song
    res = submit(studio, {"source_file_id": file_id, "voice_id": voice_id, "start_s": 60})
    assert res.status_code == 422
    # key shifts that would clash with the music are invalid
    res = submit(studio, {"source_file_id": file_id, "voice_id": voice_id, "pitch_shift": 5})
    assert res.status_code == 400


def test_voice_must_be_ready(studio, asr):
    voice = create(studio)
    file_id = upload_song(studio)
    res = submit(studio, {"source_file_id": file_id, "voice_id": voice["voice_id"]})
    assert res.status_code == 409 and res.json()["code"] == "VOICE_NOT_READY"


def test_engines_not_configured_is_503(make_client, asr):
    client = make_client(transcriber=asr, voice_ready_reference_s=8.0)
    voice_id = ready_voice(client, asr)
    res = submit(client, {"source_file_id": upload_song(client), "voice_id": voice_id})
    assert res.status_code == 503 and res.json()["code"] == "PROVIDER_NOT_CONFIGURED"


def test_cover_params_validate_sections():
    with pytest.raises(ValueError):
        CoverParams(source_file_id="a", voice_id="b", start_s=10, end_s=5)
    with pytest.raises(ValueError):
        CoverParams(source_file_id="a", voice_id="b", start_s=0, end_s=400)


# ── voice_song (F11): our AI song in the user's voice ────────────────────────
def test_voice_song_end_to_end(studio, asr):
    voice_id = ready_voice(studio, asr)
    res = studio.post("/v1/jobs", headers=H, json={"type": "voice_song", "params": {
        "prompt": "a happy birthday song for my sister", "genre": "bollywood pop",
        "duration": 20, "voice_id": voice_id}})
    assert res.status_code == 202, res.text
    job = wait_for(studio, res.json()["job_id"], timeout=30)
    assert job["status"] == "succeeded", job
    out = job["result"]
    assert out["lyrics"] and out["render_id"]
    assert out["duration"] == pytest.approx(20, abs=1.0)
    assert out["original_file_id"] != out["output_file_id"]
    for file_id in (out["output_file_id"], out["original_file_id"], *out["stems"].values()):
        assert studio.get(f"/v1/files/{file_id}/download").status_code == 200


def test_voice_song_is_short_and_needs_a_ready_voice(studio, asr):
    voice = create(studio)
    body = {"prompt": "a lullaby", "voice_id": voice["voice_id"]}
    res = studio.post("/v1/jobs", headers=H, json={"type": "voice_song",
                                                   "params": {**body, "duration": 120}})
    assert res.status_code == 400  # F11 caps songs at 60 s
    res = studio.post("/v1/jobs", headers=H, json={"type": "voice_song", "params": body})
    assert res.status_code == 409 and res.json()["code"] == "VOICE_NOT_READY"


def test_voice_song_without_music_provider_is_503(make_client, asr):
    client = make_client(transcriber=asr, voice_ready_reference_s=8.0, music_providers=[],
                         separation_provider="mock", voice_converter="mock")
    voice_id = ready_voice(client, asr)
    res = client.post("/v1/jobs", headers=H, json={"type": "voice_song", "params": {
        "prompt": "a lullaby", "voice_id": voice_id}})
    assert res.status_code == 503
