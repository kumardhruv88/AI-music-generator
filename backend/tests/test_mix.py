import numpy as np
import pytest

from automix.audio import io as aio
from automix.audio.levels import lufs, peak_db
from automix.audio.mix import MixSettings, match_loudness, mix_cover, octave_shift


def tone(freq, seconds=3.0, sr=44100, amp=0.3, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = amp * np.sin(2 * np.pi * freq * t)
    return aio.from_array(np.stack([x] * channels, 1) if channels > 1 else x, sr)


def vocal_share(out):
    """Amplitude at 440 Hz (the 'vocal') relative to 110 Hz (the 'music')."""
    spec = np.abs(np.fft.rfft(out.samples[:, 0]))
    f = np.fft.rfftfreq(out.frames, 1 / out.sr)
    return spec[np.argmin(abs(f - 440))] / spec[np.argmin(abs(f - 110))]


@pytest.mark.parametrize("user,source,shift", [
    (110, 220, -12), (220, 110, 12), (200, 220, 0), (160, 220, 0), (150, 220, -12),
    (None, 220, 0), (220, None, 0),
])
def test_octave_shift_is_zero_or_an_octave(user, source, shift):
    assert octave_shift(user, source) == shift


def test_match_loudness_hits_the_reference():
    quiet, ref = tone(440, amp=0.02), tone(440, amp=0.3)
    assert lufs(match_loudness(quiet, ref)) == pytest.approx(lufs(ref), abs=0.5)


def test_match_loudness_ignores_silence():
    silent = aio.silence(2.0, 44100, 1)
    assert match_loudness(silent, tone(440)).samples.max() == 0


def test_mix_conforms_formats_and_lengths():
    vocal = tone(440, seconds=2.0, sr=22050)  # mono, short, other rate
    music = tone(110, seconds=3.0, sr=48000, channels=2)
    out = mix_cover(vocal, music)
    assert out.sr == 44100 and out.channels == 2
    assert out.duration == pytest.approx(3.0, abs=0.01)


def test_mix_is_mastered_and_peak_safe():
    out = mix_cover(tone(440, amp=0.9), tone(110, amp=0.9),
                    MixSettings(target_lufs=-9.0))
    assert peak_db(out) <= -0.99


def test_vocal_balance_follows_the_original_vocal():
    music = tone(110, amp=0.3)
    original = tone(440, amp=0.15)
    loud = mix_cover(tone(440, amp=0.9), music, MixSettings(fade_out_s=0),
                     original_vocal=original)
    quiet = mix_cover(tone(440, amp=0.01), music, MixSettings(fade_out_s=0),
                      original_vocal=original)
    assert vocal_share(loud) == pytest.approx(vocal_share(quiet), rel=0.05)
    assert vocal_share(loud) == pytest.approx(0.5, rel=0.1)


def test_user_gain_moves_the_vocal():
    music, vocal = tone(110), tone(440)
    a = mix_cover(vocal, music, MixSettings(vocal_gain_db=0, fade_out_s=0))
    b = mix_cover(vocal, music, MixSettings(vocal_gain_db=-6, fade_out_s=0))
    assert vocal_share(b) == pytest.approx(vocal_share(a) / 2, rel=0.05)


def test_invalid_settings_rejected():
    with pytest.raises(ValueError):
        MixSettings(vocal_gain_db=40)
    with pytest.raises(ValueError):
        MixSettings(target_lufs=0)
