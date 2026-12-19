import subprocess

import numpy as np
import pytest

from automix.audio import io as aio
from automix.audio.levels import (
    SILENCE_DB,
    apply_gain,
    db_to_gain,
    fade,
    lufs,
    normalize,
    peak_db,
)
from automix.errors import AppError

SR = 44100


def tone(seconds=1.0, freq=440.0, amp=0.5, sr=SR, channels=2):
    t = np.arange(int(seconds * sr)) / sr
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return aio.Audio(np.repeat(mono[:, None], channels, axis=1), sr)


@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3"])
def test_encode_decode_round_trip(fmt):
    audio = tone(1.0)
    decoded = aio.decode(aio.encode(audio, fmt), fmt)
    assert decoded.sr == SR and decoded.channels == 2
    assert abs(decoded.duration - 1.0) < 0.1  # mp3 adds encoder padding


def test_decode_rejects_garbage(monkeypatch):
    monkeypatch.setattr(aio.shutil, "which", lambda _: None)  # no ffmpeg fallback
    with pytest.raises(aio.UnsupportedAudio) as info:
        aio.decode(b"definitely not audio", "m4a")
    assert info.value.code == "UNSUPPORTED_MEDIA" and info.value.status_code == 415


def test_decode_falls_back_to_ffmpeg(monkeypatch):
    wav = aio.encode(tone(0.5), "wav")
    monkeypatch.setattr(aio.sf, "read", _fail_first_read(aio.sf.read))
    monkeypatch.setattr(aio.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(aio.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout=wav, stderr=b""))
    assert aio.decode(b"m4a-bytes", "m4a").duration == pytest.approx(0.5, abs=0.01)


def _fail_first_read(real):
    calls = {"n": 0}

    def read(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("libsndfile: format not recognised")
        return real(*args, **kwargs)

    return read


def test_resample_and_channels():
    audio = aio.resample(tone(1.0, channels=1), 22050)
    assert audio.sr == 22050 and audio.frames == 22050
    assert aio.to_channels(audio, 2).channels == 2
    assert aio.conform(tone(1.0), 16000, 1).samples.shape == (16000, 1)


def test_trim_and_match_length():
    audio = tone(2.0)
    assert aio.trim(audio, 0.5, 1.5).duration == pytest.approx(1.0)
    assert aio.trim(audio, 1.0).duration == pytest.approx(1.0)
    assert aio.match_length(audio, 100).frames == 100
    assert aio.match_length(aio.trim(audio, 0, 0.1), SR).frames == SR
    with pytest.raises(AppError) as info:
        aio.trim(audio, 1.5, 1.0)
    assert info.value.code == "INVALID_PARAMS"


def test_gain_and_peak():
    audio = tone(amp=0.5)
    assert peak_db(audio) == pytest.approx(-6.02, abs=0.05)
    assert peak_db(apply_gain(audio, 6.0)) == pytest.approx(0.0, abs=0.05)
    assert db_to_gain(-6.0206) == pytest.approx(0.5, abs=1e-3)


def test_lufs_and_normalize_respect_peak_ceiling():
    quiet = tone(3.0, amp=0.05)
    assert lufs(quiet) < -25
    loud = normalize(quiet, target_lufs=-14.0, peak_ceiling_db=-1.0)
    assert lufs(loud) == pytest.approx(-14.0, abs=0.5)
    # a sine at -14 LUFS peaks well below -1 dBFS, so a louder target must be capped
    capped = normalize(quiet, target_lufs=0.0, peak_ceiling_db=-1.0)
    assert peak_db(capped) == pytest.approx(-1.0, abs=0.05)
    assert lufs(aio.silence(1.0, SR, 2)) == SILENCE_DB


def test_fades_are_equal_power_and_bounded():
    audio = aio.Audio(np.ones((SR, 1), dtype=np.float32), SR)
    faded = fade(audio, 0.1, 0.2).samples[:, 0]
    assert faded[0] == pytest.approx(0.0) and faded[-1] == pytest.approx(0.0, abs=1e-6)
    assert faded[SR // 2] == 1.0
    mid_in = faded[int(0.05 * SR)]
    assert mid_in == pytest.approx(np.sin(np.pi / 4), abs=0.01)  # -3 dB at the midpoint
