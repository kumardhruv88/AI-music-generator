import json

import httpx
import numpy as np
import pytest

from automix.audio import io as aio
from automix.beat import synth
from automix.beat.arrange import triad
from automix.music.providers import MockMusicProvider
from automix.remote import SpaceQuotaExceeded
from automix.restyle import studio
from automix.restyle.remix import target_tempo
from automix.restyle.spaces import AceAudio2Audio, SpaceVocalSplitter
from automix.restyle.style_transfer import reference_strength
from test_api import wait_for

SR = synth.SR
PROGRESSION = [(9, "minor"), (5, "major"), (0, "major"), (7, "major")]  # Am F C G


def song(bpm=120.0, bars=8, offset=0.25, vocal=True):
    """Stereo test song: chords panned wide, kick on every beat, a centred sung line."""
    beat = 60 / bpm
    n = int((offset + bars * 4 * beat + 1) * SR)
    left, right, centre = np.zeros(n), np.zeros(n), np.zeros(n)
    for b in range(bars):
        root, quality = PROGRESSION[b % 4]
        at = int((offset + b * 4 * beat) * SR)
        for i, pc in enumerate((0, 3 if quality == "minor" else 4, 7)):
            tone = synth.pad(48 + root + pc, 4 * beat * 0.95)
            side = left if i % 2 == 0 else right
            side[at:at + len(tone)] += tone[: n - at] * 0.6
        for k in range(4):
            j = at + int(k * beat * SR)
            hit = synth.kick()
            centre[j:j + len(hit)] += hit[: n - j] * 0.5
        if vocal:
            t = np.arange(int(3.5 * beat * SR)) / SR
            f = synth.midi_hz(72 + root)  # sings the chord root
            line = 0.25 * np.sin(2 * np.pi * f * t) * np.minimum(1, t / 0.05)
            j = at + int(0.25 * beat * SR)
            centre[j:j + len(line)] += line[: n - j]
    return np.stack([left + centre, right + centre], 1).astype(np.float32)


# ── analysis / DSP ────────────────────────────────────────────────────────────────────────


def test_song_grid_reads_tempo_key_and_chords():
    grid = studio.song_grid(aio.Audio(song(), SR))
    assert grid.bpm == pytest.approx(120, abs=1.5)
    assert grid.key_name in ("A minor", "C major")
    assert grid.first_downbeat == pytest.approx(0.25, abs=0.05)
    first = 1 if grid.start < 0 else 0
    roots = [triad(grid.tonic, grid.mode, d)[0] for d in grid.degrees[first:first + 4]]
    assert roots == [9, 5, 0, 7]


def test_backing_follows_the_grid():
    grid = studio.song_grid(aio.Audio(song(bars=4), SR))
    arr = studio.build_backing(grid, "house", "synth", 4)
    assert arr.bars == 4 and len(arr.chord_roots) == 4
    kicks = [s for s, kind, _ in arr.drums if kind == "kick"]
    assert kicks[:4] == [0, 4, 8, 12]
    assert {e.midi % 12 for e in arr.bass[:4]} == {arr.chord_roots[0]}


def test_lite_vocal_extraction_keeps_the_centre_and_sums_back():
    mix = aio.Audio(song(bars=4), SR)
    vocals, instrumental = studio.extract_vocals(mix)
    assert np.allclose(vocals.samples + instrumental.samples, mix.samples, atol=1e-4)
    chords_only = aio.Audio(song(bars=4, vocal=False), SR)
    with_voice = np.sqrt(np.mean(vocals.samples ** 2))
    without = np.sqrt(np.mean(studio.extract_vocals(chords_only)[0].samples ** 2))
    assert with_voice > 2 * without  # the wide chords and the kick mostly stay out


def test_place_crops_negative_offsets_and_duck_lowers_music():
    bus = np.zeros((100, 2))
    studio.place(bus, np.ones((50, 2)), -10 / SR)
    assert bus[:40].sum() == 80 and bus[40:].sum() == 0
    music = np.ones((SR, 2), np.float32)
    voice = np.zeros((SR, 2), np.float32)
    voice[SR // 2:] = 0.5
    ducked = studio.duck(music, voice, 2.0)
    assert ducked[0, 0] == pytest.approx(1.0)
    assert ducked[-1, 0] == pytest.approx(10 ** (-2 / 20), rel=0.01)


def test_target_tempo_and_reference_strength():
    assert target_tempo(122, 61, 128, True) == (122, 128.0, True)
    assert target_tempo(150, 75, 75, True) == (75, 75.0, True)  # half-time reading
    assert target_tempo(94, 188, 128, True) == (94, 94, False)  # too far: keep the song's
    assert target_tempo(122, 61, 128, False) == (122, 122, False)
    assert reference_strength(0) == 1.0 and reference_strength(100) == 0.2
    assert reference_strength(50) == 0.6


# ── Spaces ─────────────────────────────────────────────────────────────────────────────────


def gradio(outputs, log, event="complete"):
    def handler(request: httpx.Request):
        log.append(request)
        path = request.url.path
        if path.endswith("/gradio_api/upload"):
            return httpx.Response(200, json=["/tmp/gradio/in/upload.mp3"])
        if "/gradio_api/file=" in path:
            return httpx.Response(200, content=b"RIFF" + path.encode(),
                                  headers={"content-type": "audio/wav"})
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "ev"})
        sse = f"event: {event}\ndata: {json.dumps(outputs)}\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
    return httpx.MockTransport(handler)


def test_ace_audio2audio_sends_reference_and_strength():
    log = []
    ace = AceAudio2Audio("hf_x", transport=gradio([{"path": "/tmp/out.wav"}, {}], log))
    audio, ext = ace.restyle(b"ID3", "mp3", "dark trap, 120 BPM", 30.0, 0.44, seed=7)
    assert ext == "wav" and audio.endswith(b"/tmp/out.wav")
    call = next(r for r in log if r.url.path.endswith("/gradio_api/call/__call__"))
    data = json.loads(call.content)["data"]
    assert len(data) == 22 and data[0] == 30.0 and data[1] == "dark trap, 120 BPM"
    assert data[18] is True and data[19] == 0.44 and data[8] == "7"
    assert data[20]["path"] == "/tmp/gradio/in/upload.mp3"
    assert call.headers["authorization"] == "Bearer hf_x"
    assert str(call.url).startswith("https://ace-music-ace-step.hf.space/")


def test_space_splitter_names_stems():
    log = []
    files = [[{"path": "/tmp/song_background.wav"}, {"path": "/tmp/song_vocal.wav"}]]
    (vox, _), (inst, _) = SpaceVocalSplitter("t", transport=gradio(files, log)).split(b"x",
                                                                                        "mp3")
    assert vox.endswith(b"song_vocal.wav") and inst.endswith(b"song_background.wav")
    call = next(r for r in log if r.url.path.endswith("/call/sound_separate"))
    data = json.loads(call.content)["data"]
    assert len(data) == 28 and data[1] == ["vocal", "background"] and data[-1] == "WAV"


def test_gpu_reason_is_short_and_friendly():
    from automix.errors import ProviderError
    from automix.restyle.spaces import gpu_reason
    raw = 'sep: free GPU quota reached ({"error": "You have exceeded your ZeroGPU runs limit"})'
    assert gpu_reason(SpaceQuotaExceeded(raw)) == "today's free GPU quota is used up"
    assert gpu_reason(ProviderError("hfspace: Space error (hidden).")) == (
        "the free GPU is busy right now")


def test_quota_error_is_retryable():
    ace = AceAudio2Audio("t", transport=gradio(
        {"error": "ZeroGPU quota exceeded"}, [], event="error"))
    with pytest.raises(SpaceQuotaExceeded):
        ace.restyle(b"x", "mp3", "c", 10, 0.5)


# ── jobs ──────────────────────────────────────────────────────────────────────────────────


def _upload(client, x):
    data = aio.encode(aio.Audio(x, SR), "wav")
    res = client.post("/v1/files", files={"file": ("song.wav", data, "audio/wav")},
                      headers={"X-Client-Id": "dj"})
    assert res.status_code in (200, 201), res.text
    return res.json()["file_id"]


def _run(client, kind, **params):
    res = client.post("/v1/jobs", json={"type": kind, "params": params},
                      headers={"X-Client-Id": "dj"})
    assert res.status_code == 202, res.text
    return wait_for(client, res.json()["job_id"], timeout=90)


class FakeRestyler:
    name, model = "fake-a2a", "fake"

    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def restyle(self, audio, ext, caption, duration, strength, seed=None):
        self.calls.append((caption, duration, strength))
        if self.fail:
            raise SpaceQuotaExceeded("fake-a2a: free GPU quota reached")
        x = aio.decode(audio, ext)
        return aio.encode(aio.Audio(x.samples[:, ::-1] * 0.5, x.sr), "wav"), "wav"


class FakeSplitter:
    name, model = "fake-sep", "fake"

    def split(self, audio, ext):
        x = aio.decode(audio, ext)
        mid = x.samples.mean(axis=1, keepdims=True).repeat(2, 1)
        return ((aio.encode(aio.Audio(mid, x.sr), "wav"), "wav"),
                (aio.encode(aio.Audio(x.samples - mid, x.sr), "wav"), "wav"))


def test_style_transfer_ai_job(make_client):
    restyler = FakeRestyler()
    client = make_client(restyler=restyler)
    job = _run(client, "style_transfer", file_id=_upload(client, song()), style="dark-trap",
               intensity=70, duration=12)
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["mode"] == "ai" and r["provider"] == "fake-a2a" and not r["warnings"]
    caption, duration, strength = restyler.calls[0]
    assert "808" in caption and "120 BPM" in caption and duration == pytest.approx(12, abs=0.1)
    assert strength == pytest.approx(0.44)
    for url in (r["output_url"], r["original_url"]):
        assert client.get(url.replace("http://testserver", "")).status_code == 200


def test_style_transfer_falls_back_to_studio_on_quota(make_client):
    client = make_client(restyler=FakeRestyler(fail=True))
    job = _run(client, "style_transfer", file_id=_upload(client, song()),
               style="french-house", intensity=80, duration=12)
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["mode"] == "studio"
    assert r["warnings"] == ["AI restyle skipped: today's free GPU quota is used up. Used the "
                             "studio restyle instead."]
    assert r["bpm"] == pytest.approx(120, abs=1.5) and r["duration"] >= 11


def test_remix_studio_job_with_lite_separation(client):
    job = _run(client, "remix", file_id=_upload(client, song(bpm=120)), genre="edm",
               duration=12, mode="studio")
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["separation"] == "lite" and r["mode"] == "studio"
    assert r["bpm"] == 128 and r["tempo_matched"] and r["stretch"] == pytest.approx(128 / 120,
                                                                                     rel=0.02)
    for url in (r["output_url"], r["vocals_url"], r["instrumental_url"]):
        res = client.get(url.replace("http://testserver", ""))
        assert res.status_code == 200 and len(res.content) > 5_000


def test_remix_ai_job_uses_splitter_and_generator(make_client):
    client = make_client(music_providers=[MockMusicProvider()], splitter=FakeSplitter())
    job = _run(client, "remix", file_id=_upload(client, song(bpm=100)), genre="synthwave",
               duration=12)
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["separation"] == "fake-sep" and r["mode"] == "ai" and r["provider"] == "mock"
    assert r["original_bpm"] == pytest.approx(100, abs=1.5)


def test_remix_keeps_tempo_when_too_far(client):
    job = _run(client, "remix", file_id=_upload(client, song(bpm=96)), genre="edm",
               duration=12, mode="studio")
    r = job["result"]
    assert job["status"] == "succeeded" and not r["tempo_matched"]
    assert "too far" in r["warnings"][0]
