"""Put a converted vocal back on the original music.

The converter returns the vocal at an arbitrary level, so it is first matched to the loudness
of the original vocal stem: that keeps the producer's vocal/music balance. User gains apply
on top, then fades and a peak-safe loudness normalise for the final master.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from automix.audio.io import Audio, conform, match_length
from automix.audio.levels import SILENCE_DB, apply_gain, fade, lufs, normalize

MIX_SR = 44100
MIX_CHANNELS = 2


@dataclass(frozen=True)
class MixSettings:
    vocal_gain_db: float = 0.0
    music_gain_db: float = 0.0
    fade_in_s: float = 0.0
    fade_out_s: float = 1.5
    target_lufs: float = -14.0

    def __post_init__(self) -> None:
        for name in ("vocal_gain_db", "music_gain_db"):
            if not -24.0 <= getattr(self, name) <= 12.0:
                raise ValueError(f"{name} must be between -24 and +12 dB")
        if not (0 <= self.fade_in_s <= 10 and 0 <= self.fade_out_s <= 10):
            raise ValueError("fades must be 0-10 s")
        if not -24.0 <= self.target_lufs <= -6.0:
            raise ValueError("target_lufs must be -24 to -6")


def octave_shift(user_f0_hz: float | None, source_f0_hz: float | None) -> int:
    """0 or +-12 semitones only: shifting the vocal by any other amount puts it in a different
    key from the untouched music. Shift when the singer sits more than half an octave away."""
    if not user_f0_hz or not source_f0_hz:
        return 0
    semitones = 12 * math.log2(user_f0_hz / source_f0_hz)
    if semitones > 6:
        return 12
    if semitones < -6:
        return -12
    return 0


def match_loudness(audio: Audio, reference: Audio, max_gain_db: float = 24.0) -> Audio:
    """Gain `audio` to the loudness of `reference` (bounded, and a no-op for silence)."""
    have, want = lufs(audio), lufs(reference)
    if have <= SILENCE_DB or want <= SILENCE_DB:
        return audio
    return apply_gain(audio, float(np.clip(want - have, -max_gain_db, max_gain_db)))


def mix_cover(vocal: Audio, music: Audio, settings: MixSettings | None = None, *,
              original_vocal: Audio | None = None) -> Audio:
    settings = settings or MixSettings()
    music = conform(music, MIX_SR, MIX_CHANNELS)
    vocal = match_length(conform(vocal, MIX_SR, MIX_CHANNELS), music.frames)
    if original_vocal is not None:
        vocal = match_loudness(vocal, conform(original_vocal, MIX_SR, MIX_CHANNELS))
    vocal = apply_gain(vocal, settings.vocal_gain_db)
    music = apply_gain(music, settings.music_gain_db)
    mixed = Audio((vocal.samples + music.samples).astype(np.float32), MIX_SR)
    mixed = fade(mixed, settings.fade_in_s, min(settings.fade_out_s, mixed.duration / 2))
    return normalize(mixed, settings.target_lufs)
