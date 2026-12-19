"""The streamed / chunked DSP (kept small for the 512 MB free server) must match the
whole-array versions it replaced."""

import numpy as np
import pyloudnorm
from scipy.signal import sosfilt

from automix.audio.io import Audio
from automix.audio.levels import limit, lufs
from automix.mixing import dsp

SR = 44100


def noise(seconds, amp=0.3, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    env = np.abs(np.sin(np.linspace(0, 20, n)))[:, None]
    return (amp * rng.standard_normal((n, 2)) * env).astype(np.float32)


def test_streamed_lufs_matches_pyloudnorm():
    for seconds, amp in [(0.5, 0.3), (3.3, 0.01), (12.7, 0.5)]:
        x = noise(seconds, amp)
        ref = pyloudnorm.Meter(SR).integrated_loudness(x.astype(np.float64))
        assert abs(lufs(Audio(x, SR)) - ref) < 0.01


def test_chunked_filter_matches_one_pass():
    x = noise(12.3)
    sos = np.concatenate([dsp.shelf(SR, 100.0, 6.0, "low"), dsp.peaking(SR, 2500.0, 4.0)])
    out = dsp.apply_sos(x, sos)
    assert out.dtype == np.float32
    assert np.max(np.abs(out - sosfilt(sos, x, axis=0))) < 1e-5


def test_in_place_limiter_matches_copying_one():
    x = noise(11.0, amp=0.9)
    copied = limit(Audio(x.copy(), SR), -1.0).samples
    buf = x.copy()
    in_place = limit(Audio(buf, SR), -1.0, inplace=True).samples
    assert in_place is buf and np.allclose(in_place, copied)
    assert np.max(np.abs(copied)) <= 10 ** (-1 / 20) + 1e-6
