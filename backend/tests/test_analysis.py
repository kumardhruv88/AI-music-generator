import numpy as np
import pytest

from automix.analysis.rhythm import SR, analyse_rhythm
from automix.analysis.tonal import camelot, detect_key, energy_label
from automix.audio import io as aio

RNG = np.random.default_rng(0)


def drums(bpm, seconds=20.0, offset=0.37):
    """Kick on 1 and 3 (accented on 1, as real bars are), snare on 2 and 4, eighth-note hats.
    Returns (signal, beat times)."""
    x = np.zeros(int(seconds * SR))
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 12)
    snare = RNG.standard_normal(t.size) * np.exp(-t * 25) * 0.5
    hat = RNG.standard_normal(660) * np.exp(-np.arange(660) / SR * 150) * 0.2
    beat, truth, n, tt = 60 / bpm, [], 0, offset
    while tt < seconds - 0.3:
        i = int(tt * SR)
        truth.append(tt)
        x[i:i + kick.size] += kick * {0: 1.0, 2: 0.5}.get(n % 4, 0.0)
        if n % 4 in (1, 3):
            x[i:i + snare.size] += snare
        for h in (0, 0.5):
            j = int((tt + h * beat) * SR)
            x[j:j + hat.size] += hat
        n, tt = n + 1, tt + beat
    return (x + 0.01 * RNG.standard_normal(x.size)).astype(np.float32), np.array(truth)


def f_measure(est, ref, tol=0.07):
    est = np.asarray(est)
    hits = sum(bool(np.any(np.abs(est - r) < tol)) for r in ref)
    p, r = hits / max(len(est), 1), hits / len(ref)
    return 2 * p * r / max(p + r, 1e-9)


@pytest.mark.parametrize("bpm", [90, 100, 120, 128, 140, 174])
def test_tempo_and_beats(bpm):
    x, truth = drums(bpm)
    r = analyse_rhythm(x)
    assert r.bpm == pytest.approx(bpm, rel=0.01)
    assert f_measure(r.beat_times, truth) >= 0.95
    downbeats_ok = [np.any(np.abs(truth[::4] - d) < 0.07) for d in r.downbeat_times]
    assert np.mean(downbeats_ok) >= 0.9


def test_half_time_reading_is_offered():
    x, _ = drums(70)  # eighth-note hats make 140 an equally valid reading
    r = analyse_rhythm(x)
    assert {round(r.bpm), round(r.bpm_alternative)} == {70, 140}


def test_silence_has_no_beats():
    r = analyse_rhythm(np.zeros(SR * 5, dtype=np.float32))
    assert r.bpm == 0 and r.beat_times == []


def tone(midi, dur=1.0):
    t = np.arange(int(dur * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    return sum((0.5 / k) * np.sin(2 * np.pi * f * k * t) for k in range(1, 5)) * np.exp(-t * 1.5)


def progression(chords):
    return np.concatenate([sum(tone(m) for m in c) for c in chords]).astype(np.float32)


@pytest.mark.parametrize("chords,name,code", [
    ([[60, 64, 67], [53, 57, 60], [55, 59, 62], [60, 64, 67]] * 4, "C major", "8B"),
    ([[57, 60, 64], [50, 53, 57], [52, 56, 59], [57, 60, 64]] * 4, "A minor", "8A"),
    ([[55, 59, 62], [60, 64, 67], [62, 66, 69], [55, 59, 62]] * 4, "G major", "9B"),
    ([[50, 53, 57], [55, 58, 62], [57, 61, 64], [50, 53, 57]] * 4, "D minor", "7A"),
])
def test_key_detection(chords, name, code):
    key = detect_key(progression(chords))
    assert key.name == name and key.camelot == code


def test_camelot_wheel():
    assert [camelot(pc, m) for pc, m in [(0, "major"), (9, "minor"), (4, "minor"),
                                          (6, "major"), (5, "major"), (11, "major")]] == \
        ["8B", "8A", "9A", "2B", "7B", "1B"]


def test_energy_bands():
    assert energy_label(-8, 7)[0] == "high"
    assert energy_label(-28, 0.5)[0] == "low"
    assert energy_label(-16, 3)[0] == "medium"


def test_analyze_api_and_cache(client):
    x, _ = drums(120, seconds=12)
    data = aio.encode(aio.from_array(np.stack([x, x], 1), SR), "wav")
    up = client.post("/v1/files", files={"file": ("beat.wav", data, "audio/wav")},
                     headers={"X-Client-Id": "dj"}).json()
    first = client.post("/analyze", json={"file_id": up["file_id"]})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["bpm"] == pytest.approx(120, rel=0.01) and not body["cached"]
    assert len(body["beat_times"]) >= 20 and body["downbeat_times"]
    assert body["energy"] in {"low", "medium", "high"} and body["loudness_lufs"] < 0
    again = client.post("/v1/analysis", json={"file_id": up["file_id"]}).json()
    assert again["cached"] and again["beat_times"] == body["beat_times"]
    assert client.post("/analyze", json={"file_id": "missing"}).status_code == 404
