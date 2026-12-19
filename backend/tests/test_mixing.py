import numpy as np
import pytest

from automix.analysis.rhythm import analyse_rhythm
from automix.audio import io as aio
from automix.audio.levels import lufs, peak_db
from automix.mixing.dsp import pan, shelf, split_bands, wsola
from automix.mixing.planner import TrackInfo, camelot_compatible, fold_tempo, plan_mix, snap_bars
from test_analysis import drums
from test_api import wait_for

SR = 44100


# ── planner ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("a,b,ratio,ok", [
    (128, 124, 128 / 124, True), (140, 70, 1.0, True), (70, 140, 1.0, True),
    (128, 100, 1.0, False), (0, 120, 1.0, False),
])
def test_fold_tempo(a, b, ratio, ok):
    r, matched = fold_tempo(a, b)
    assert matched is ok and r == pytest.approx(ratio)


def test_bars_snap_to_musical_lengths():
    assert snap_bars(8.0, 128) == 4      # 8 s ~ 4.3 bars
    assert snap_bars(15.0, 128) == 8
    assert snap_bars(0.5, 128) == 1


@pytest.mark.parametrize("a,b,ok", [("8A", "8A", True), ("8A", "9A", True), ("12B", "1B", True),
                                     ("8A", "8B", True), ("8A", "10A", False),
                                     ("8A", "9B", False), (None, "8A", None)])
def test_camelot_rules(a, b, ok):
    assert camelot_compatible(a, b) is ok


def grid(bpm, duration, first=0.5):
    beats = list(np.arange(first, duration, 60 / bpm))
    return TrackInfo(bpm=bpm, duration=duration, beats=beats, downbeats=beats[::4])


def test_plan_exits_on_a_phrase_before_the_outro():
    a, b = grid(128, 180), grid(124, 200)
    plan = plan_mix(a, b, 15.0)
    assert plan.beatmatched and plan.bars == 8
    assert plan.a_exit_s in a.downbeats
    assert a.downbeats.index(plan.a_exit_s) % 8 == 0
    assert plan.a_exit_s + plan.transition_s <= 180 * 0.92
    assert plan.b_entry_s == b.downbeats[0]
    assert plan.b_overlap_src_s == pytest.approx(plan.transition_s * 128 / 124)


def test_key_clash_shortens_and_far_tempos_crossfade():
    a, b = grid(128, 180), grid(126, 180)
    a.camelot, b.camelot = "8A", "3B"
    plan = plan_mix(a, b, 15.0)
    assert plan.bars == 4 and plan.key_compatible is False and plan.warnings
    far = plan_mix(grid(128, 120), grid(95, 120), 6.0)
    assert not far.beatmatched and far.transition_s == pytest.approx(6.0)


# ── dsp ──────────────────────────────────────────────────────────────────────
def test_band_split_sums_flat():
    x = np.random.default_rng(1).standard_normal((SR, 2)).astype(np.float32)
    x[: SR // 10] = 0.0  # start from silence so the filters' start-up isn't in the spectrum
    x[-SR // 10:] = 0.0
    lo, hi = split_bands(x, SR)
    spec = np.abs(np.fft.rfft(x[:, 0]))
    err = np.abs(np.abs(np.fft.rfft((lo + hi)[:, 0])) - spec).max() / spec.max()
    assert err < 1e-3  # Linkwitz-Riley: flat magnitude (only an all-pass phase shift)


def test_shelf_boost_hits_its_gain():
    from scipy.signal import sosfreqz
    _, h = sosfreqz(shelf(SR, 100.0, 6.0, "low"), worN=[20.0, 10000.0], fs=SR)
    db = 20 * np.log10(np.abs(h))
    assert db[0] == pytest.approx(6.0, abs=0.3) and abs(db[1]) < 0.2


def test_constant_power_pan():
    x = np.ones((10, 2), np.float32)
    left = pan(x, -1.0)
    assert left[0, 1] == pytest.approx(0.0, abs=1e-6) and left[0, 0] == pytest.approx(np.sqrt(2))


def test_wsola_changes_tempo_not_pitch():
    d, _ = drums(120, seconds=16)
    x = aio.resample(aio.from_array(d, 22050), SR).samples
    r = analyse_rhythm(aio.resample(aio.Audio(wsola(x, 1.05), SR), 22050).samples[:, 0])
    assert r.bpm == pytest.approx(126, rel=0.01)


# ── end to end ───────────────────────────────────────────────────────────────
def upload(client, bpm, seconds, name):
    d, _ = drums(bpm, seconds=seconds)
    x = aio.resample(aio.from_array(np.stack([d, d], 1), 22050), SR)
    res = client.post("/v1/files", headers={"X-Client-Id": "dj"},
                      files={"file": (name, aio.encode(x, "wav"), "audio/wav")})
    return res.json()["file_id"]


def test_mix_end_to_end(client):
    a, b = upload(client, 128, 60, "a.wav"), upload(client, 124, 50, "b.wav")
    res = client.post("/mix", headers={"X-Client-Id": "dj"}, json={
        "file_id_a": a, "file_id_b": b, "crossfade_duration": 8, "bass_boost": 0.3,
        "eq_transition": True, "unknown_legacy_field": 1})
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["target_bpm"] == pytest.approx(128, rel=0.01)
    assert out["bpm_a"] == pytest.approx(128, rel=0.01)
    assert out["bpm_b"] == pytest.approx(124, rel=0.01)
    t = out["transition"]
    assert t["beatmatched"] and t["bars"] == 4
    mix = aio.decode(client.get(f"/v1/files/{out['output_file_id']}/download").content)
    assert out["duration"] == pytest.approx(mix.duration, abs=0.05)
    assert peak_db(mix) <= -0.9 and lufs(mix) == pytest.approx(-14, abs=1.5)
    # the overlap stays on one beat grid: tempo inside the transition is A's
    start = t["a_exit_s"]
    window = aio.trim(mix, start, start + t["transition_s"])
    r = analyse_rhythm(aio.resample(aio.to_mono(window), 22050).samples[:, 0])
    assert r.bpm == pytest.approx(128, rel=0.02)


def test_mix_rejects_same_track_and_runs_as_job(client):
    a = upload(client, 120, 30, "a.wav")
    assert client.post("/mix", json={"file_id_a": a, "file_id_b": a}).status_code == 422
    b = upload(client, 120, 30, "b.wav")
    job = client.post("/v1/jobs", json={"type": "mix", "params": {
        "file_id_a": a, "file_id_b": b, "crossfade_duration": 4}}).json()
    assert wait_for(client, job["job_id"], timeout=60)["status"] == "succeeded"


def test_limiter_masters_loud_without_clipping():
    from automix.audio.levels import master
    d, _ = drums(120, seconds=10)
    t = np.arange(d.size) / 22050
    song = d + 0.15 * np.sin(2 * np.pi * 55 * t) + 0.08 * np.sin(2 * np.pi * 330 * t)  # bass, pad
    out = master(aio.from_array(song.astype(np.float32), 22050), -14.0, -1.0)
    assert peak_db(out) <= -0.99
    assert lufs(out) == pytest.approx(-14.0, abs=1.0)
