import struct

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from automix.audio import io as aio
from automix.beat.arrange import STYLES, arrange, choose_chords, render, triad
from automix.beat.midi import to_midi
from automix.beat.transcribe import (
    Note,
    Sketch,
    estimate_key,
    fit_tempo,
    snap_to_scale,
    transcribe,
    tuning_offset,
)
from automix.errors import ProviderError
from automix.music.providers import MockMusicProvider
from test_api import wait_for

SR = 16000
BIRTHDAY = [(67, .75), (67, .25), (69, 1), (67, 1), (72, 1), (71, 2),
            (67, .75), (67, .25), (69, 1), (67, 1), (74, 1), (72, 2)]


def hum(melody=BIRTHDAY, bpm=100, detune=-0.3, sr=SR, seed=0):
    """A sung-like melody: off-tune, vibrato, three harmonics, breath noise, note gaps."""
    rng = np.random.default_rng(seed)
    parts = []
    for midi, beats in melody:
        d = beats * 60 / bpm
        t = np.arange(int(d * sr)) / sr
        f = 440 * 2 ** ((midi + detune - 69) / 12) * (1 + 0.006 * np.sin(2 * np.pi * 5 * t))
        env = np.minimum(1, t / 0.02) * np.minimum(1, (d - t) / 0.04)
        tone = sum(np.sin(2 * np.pi * k * np.cumsum(f) / sr) / k for k in (1, 2, 3))
        parts.append(0.3 * tone * env + 0.003 * rng.standard_normal(len(t)))
    return np.concatenate(parts).astype(np.float32)


def beatbox(pattern="khshkksh" * 2, bpm=90, sr=SR, seed=1):
    rng = np.random.default_rng(seed)

    def kick():
        t = np.arange(int(.15 * sr)) / sr
        return np.sin(2 * np.pi * np.cumsum(60 + 80 * np.exp(-t / .02)) / sr) * np.exp(-t / .05)

    def snare():
        t = np.arange(int(.12 * sr)) / sr
        noise = rng.standard_normal(len(t)) * np.exp(-t / .04) * 0.5
        return sosfilt(butter(2, (1500, 4000), "bandpass", fs=sr, output="sos"), noise)

    def hat():
        noise = rng.standard_normal(800) * np.exp(-np.arange(800) / 160) * 0.5
        return sosfilt(butter(4, 6000, "highpass", fs=sr, output="sos"), noise)

    step = 60 / bpm / 2
    out = np.zeros(int(len(pattern) * step * sr) + sr)
    for i, p in enumerate(pattern):
        s = {"k": kick, "s": snare, "h": hat}[p]()
        j = int(i * step * sr)
        out[j:j + len(s)] += s
    return out.astype(np.float32)


# ── transcription ─────────────────────────────────────────────────────────────────────────


def test_hummed_melody_is_transcribed_note_for_note():
    sketch = transcribe(hum(), 100)
    assert sketch.kind == "melodic" and sketch.key_name == "G major"
    assert [n.midi for n in sketch.notes] == [m for m, _ in BIRTHDAY]  # detune corrected
    assert [n.step for n in sketch.notes][:6] == [0, 3, 4, 8, 12, 16]  # dotted 8th + 16th
    assert sketch.bars == 4 and sketch.performed_bpm == pytest.approx(100, abs=2)


def test_melody_keeps_its_rhythm_when_hummed_off_tempo():
    sketch = transcribe(hum(bpm=92), 100)
    assert sketch.performed_bpm == pytest.approx(92, abs=2)
    assert [n.step for n in sketch.notes][:6] == [0, 3, 4, 8, 12, 16]


def test_beatbox_becomes_a_drum_pattern():
    sketch = transcribe(beatbox(), 90)
    assert sketch.kind == "percussive" and sketch.bars == 2
    by_step = {h.step: h.kind for h in sketch.hits}
    for step in (0, 8, 10, 16, 24, 26):
        assert by_step.get(step) == "kick"
    for step in (4, 12, 20, 28):
        assert by_step.get(step) == "snare"
    assert sum(k == "hat" for k in by_step.values()) >= 3


def test_input_type_can_be_forced():
    assert transcribe(hum(), 100, force="percussive").kind == "percussive"


def test_tuning_offset_and_scale_snapping():
    assert tuning_offset(np.array([60.3, 62.28, 64.32])) == pytest.approx(0.3, abs=0.02)
    assert tuning_offset(np.array([59.8, 61.82])) == pytest.approx(-0.19, abs=0.02)
    assert snap_to_scale(61, 0, (0, 2, 4, 5, 7, 9, 11), 61.4) == 62  # C# -> D in C major
    assert snap_to_scale(61, 0, (0, 2, 4, 5, 7, 9, 11), 60.6) == 60


def test_key_estimate_from_notes():
    c_major = np.array([60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60])
    assert estimate_key(c_major, np.ones(len(c_major))) == (0, "major")
    a_minor = np.array([57, 60, 64, 57, 59, 60, 62, 64, 57, 57])
    assert estimate_key(a_minor, np.ones(len(a_minor))) == (9, "minor")


def test_tempo_fit_prefers_the_grid_the_performer_used():
    onsets = np.arange(12) * 60 / 84 / 2  # 8th notes at 84 BPM
    assert fit_tempo(onsets, 90) == pytest.approx(84, abs=1)


# ── arrangement ───────────────────────────────────────────────────────────────────────────


def _sketch(notes, tonic=0, mode="major", bars=1):
    return Sketch("melodic", 100, bars, notes=[
        Note(0, 0, m, midi=m, step=s, steps=n) for m, s, n in notes], tonic=tonic, mode=mode)


def test_chords_follow_the_melody():
    sketch = _sketch([(60, 0, 4), (64, 4, 4), (67, 8, 8),  # bar 1: C E G -> C
                      (67, 16, 4), (71, 20, 4), (74, 24, 8)], bars=2)  # bar 2: G B D -> G
    degrees = choose_chords(sketch, 2)
    assert [triad(0, "major", d)[0] for d in degrees] == [0, 7]


def test_genres_and_instruments_shape_the_arrangement():
    sketch = transcribe(hum(), 100)
    techno = arrange(sketch, genre="techno", instrument="piano", bpm=124)
    kicks = sorted(s for s, kind, _ in techno.drums if kind == "kick")
    assert kicks[:4] == [32, 36, 40, 44]  # four on the floor after the 2-bar intro
    assert techno.lead and techno.bass

    bass_lead = arrange(sketch, genre="trap", instrument="synth", bpm=140)
    assert bass_lead.lead and not bass_lead.bass  # the hummed line is the bass line
    assert max(e.midi for e in bass_lead.lead) < 60

    drums = arrange(sketch, genre="lofi", instrument="drums", bpm=85)
    assert not drums.lead and not drums.bass and not drums.chords and drums.drums
    assert drums.duration <= 41


def test_beatbox_groove_replaces_genre_drums():
    sketch = transcribe(beatbox(), 90)
    arr = arrange(sketch, genre="synthwave", instrument="ambient", bpm=90)
    kicks = {s % 32 for s, kind, _ in arr.drums if kind == "kick"}
    assert {0, 8, 10} <= kicks and 4 not in kicks  # theirs, not the genre's 4-on-the-floor
    assert arr.chords  # harmony is added under a groove


def test_render_and_midi():
    sketch = transcribe(hum(), 100)
    arr = arrange(sketch, genre="lofi", instrument="piano", bpm=90)
    audio = render(arr)
    assert audio.shape[1] == 2 and np.isfinite(audio).all() and np.abs(audio).max() > 0.05
    midi = to_midi(arr)
    assert midi[:4] == b"MThd"
    fmt, ntracks, ppq = struct.unpack(">HHH", midi[8:14])
    assert (fmt, ntracks, ppq) == (1, 5, 480)  # tempo, idea, chords, bass, drums
    assert midi.count(b"MTrk") == 5
    tempo = round(60_000_000 / 90)
    assert tempo.to_bytes(3, "big") in midi


def test_every_style_renders():
    sketch = transcribe(beatbox(), 90)
    for genre in STYLES:
        assert np.abs(render(arrange(sketch, genre=genre, instrument="synth", bpm=90))).max() > 0


# ── job / API ─────────────────────────────────────────────────────────────────────────────


def _upload(client, x, name="idea.wav"):
    data = aio.encode(aio.from_array(x[:, None], SR), "wav")
    res = client.post("/v1/files", files={"file": (name, data, "audio/wav")},
                      headers={"X-Client-Id": "hummer"})
    assert res.status_code in (200, 201), res.text
    return res.json()["file_id"]


def _run(client, **params):
    res = client.post("/v1/jobs", json={"type": "voice_to_beat", "params": params},
                      headers={"X-Client-Id": "hummer"})
    assert res.status_code == 202, res.text
    return wait_for(client, res.json()["job_id"], timeout=60)


def test_voice_to_beat_sketch_job(client):
    job = _run(client, file_id=_upload(client, hum()), genre="lofi", instrument="piano",
               bpm=88, mode="sketch")
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["mode"] == "sketch" and r["input_type"] == "melodic" and r["bpm"] == 88
    assert r["key"] == "G major" and len(r["notes"]) == 12 and r["notes"][0]["note"] == "G4"
    audio = client.get(f"/v1/files/{r['output_file_id']}/download")
    assert audio.status_code == 200 and len(audio.content) > 10_000
    midi = client.get(f"/v1/files/{r['midi_file_id']}/download")
    assert midi.content[:4] == b"MThd" and midi.headers["content-type"] == "audio/midi"


def test_voice_to_beat_ai_job_layers_the_idea_on_the_backing(make_client):
    client = make_client(music_providers=[MockMusicProvider()])
    job = _run(client, file_id=_upload(client, hum()), genre="synthwave", instrument="piano",
               bpm=110, mode="ai")
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["mode"] == "ai" and r["provider"] == "mock" and not r["warnings"]
    assert r["bpm"] == pytest.approx(110, rel=0.05)
    assert r["duration"] >= 15


class _Down:
    name, model, sample_rate = "down", "none", 44100

    def generate(self, req, progress):
        raise ProviderError("quota exhausted")


def test_ai_failure_falls_back_to_the_sketch(make_client):
    client = make_client(music_providers=[_Down()])
    job = _run(client, file_id=_upload(client, beatbox()), genre="trap", instrument="synth",
               bpm=140, mode="ai")
    assert job["status"] == "succeeded", job
    r = job["result"]
    assert r["mode"] == "sketch" and r["input_type"] == "percussive" and r["hits"] >= 8
    assert "AI production unavailable" in r["warnings"][0]


def test_silence_and_too_short_are_rejected(client):
    job = _run(client, file_id=_upload(client, np.zeros(SR * 3, np.float32)), mode="sketch")
    assert job["status"] == "failed" and job["error"]["code"] == "NO_AUDIO"
    res = client.post("/v1/jobs", json={"type": "voice_to_beat", "params": {
        "file_id": _upload(client, hum()[: SR // 2], "short.wav")}},
        headers={"X-Client-Id": "hummer"})
    assert res.status_code == 422 and res.json()["code"] == "TOO_SHORT"
