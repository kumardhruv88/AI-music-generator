import numpy as np
import pytest

from automix.audio.io import Audio
from automix.voice.quality import analyse
from automix.voice.reference import MAX_REFERENCE_S, build_reference, voiced_segments

SR = 44100
RNG = np.random.default_rng(7)


def sung(seconds, f0=220.0, amp=0.3):
    """Voice-like signal: harmonics + vibrato."""
    t = np.arange(int(seconds * SR)) / SR
    f = f0 * 2 ** (0.3 * np.sin(2 * np.pi * 5 * t) / 12)
    phase = 2 * np.pi * np.cumsum(f) / SR
    return amp * sum((0.6 / k) * np.sin(k * phase) for k in range(1, 6))


def audio(*parts):
    return Audio(np.concatenate(parts).astype(np.float32)[:, None], SR)


def gap(seconds, noise=1e-4):
    return noise * RNG.standard_normal(int(seconds * SR))


def test_clean_singing_passes_with_high_score():
    report = analyse(audio(gap(0.5), sung(12), gap(0.5)))
    assert report.verdict == "pass", report.issues
    assert report.score >= 70
    assert report.median_f0_hz == pytest.approx(220, rel=0.03)
    assert report.voiced_s > 10


def test_too_short_fails():
    report = analyse(audio(sung(3)))
    assert report.verdict == "fail"
    assert any("Too short" in i for i in report.issues)


def test_noisy_recording_fails_or_warns():
    clean = sung(12)
    noisy = clean + 0.2 * RNG.standard_normal(clean.size)
    report = analyse(audio(noisy))
    assert report.verdict in {"fail", "warn"}
    assert report.score < analyse(audio(gap(0.5), clean, gap(0.5))).score


def test_clipping_is_detected():
    clipped = np.clip(sung(12, amp=3.0), -1, 1)
    report = analyse(audio(gap(0.5), clipped, gap(0.5)))
    assert report.verdict == "fail"
    assert report.clipping_pct > 1


def test_no_voice_fails():
    report = analyse(audio(0.2 * RNG.standard_normal(SR * 10)))
    assert report.verdict == "fail"
    assert any("barely hear" in i for i in report.issues)


def test_voiced_segments_bridge_short_gaps_and_skip_silence():
    a = audio(gap(1), sung(2), gap(0.1), sung(2), gap(2), sung(3), gap(1))
    segs = voiced_segments(a)
    assert len(segs) == 2  # the 0.1 s breath is bridged, the 2 s pause is not
    assert segs[0].start_s == pytest.approx(1.0, abs=0.1)
    assert segs[0].duration == pytest.approx(4.1, abs=0.2)


def test_reference_is_capped_normalised_and_prefers_clean_segments():
    clean = audio(gap(0.5), sung(20, 220), gap(0.5))
    noisy_part = sung(20, 330) + 0.05 * RNG.standard_normal(int(20 * SR))
    noisy = audio(gap(0.5), noisy_part, gap(0.5))
    ref, used = build_reference([noisy, clean])
    assert ref.sr == 44100 and ref.channels == 1
    assert ref.duration <= MAX_REFERENCE_S + 0.1
    assert used == pytest.approx(MAX_REFERENCE_S, abs=0.5)
    # the clean 220 Hz take dominates the reference
    assert analyse(ref).median_f0_hz == pytest.approx(220, rel=0.05)


def test_reference_from_nothing_voiced_is_empty():
    ref, used = build_reference([audio(gap(5))])
    assert used == 0 and ref.frames == 0
