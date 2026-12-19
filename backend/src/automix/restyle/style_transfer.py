"""Style transfer (F07): play a track back in another genre.

ai      ACE-Step v1 Audio2Audio re-renders the section from a style caption (plus the song's own
        key and tempo), keeping its structure. Intensity sets how far it may move away from the
        original: reference strength = 1 - intensity/100 * 0.8.
studio  free and on-server: the song's beat grid, key and chord per bar drive a genre backing
        (drums, bass, chords) that is blended with a style-coloured copy of the original.
        Used on request, and automatically when the free GPU quota is used up.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from automix.audio.io import Audio, decode, encode, read_section
from automix.audio.levels import master
from automix.beat import synth
from automix.beat.arrange import render
from automix.errors import AppError
from automix.jobs import JobContext
from automix.mixing.dsp import apply_sos, shelf
from automix.restyle import studio
from automix.restyle.spaces import Restyler, gpu_reason
from automix.storage import FileService

log = logging.getLogger(__name__)

Style = Literal["dark-trap", "soul-hiphop", "french-house", "epic-cinematic"]
MIN_INPUT_S = 5.0

CAPTIONS: dict[str, str] = {
    "dark-trap": "dark atmospheric trap, heavy 808 sub bass, rolling hi-hats, eerie bells, "
                 "minor key",
    "soul-hiphop": "chopped soul sample, boom bap drums, warm vinyl, gospel chords",
    "french-house": "filtered disco house, four-on-the-floor, vocoder, funky bass, "
                    "sidechain pump",
    "epic-cinematic": "epic orchestral, huge drums, brass swells, string ostinato, "
                      "cinematic build",
}
# studio fallback: (arrange style, chord instrument)
BACKINGS: dict[str, tuple[str, str]] = {
    "dark-trap": ("trap", "ambient"),
    "soul-hiphop": ("boombap", "piano"),
    "french-house": ("house", "synth"),
    "epic-cinematic": ("cinematic", "ambient"),
}
NAMES = {"dark-trap": "Dark Trap", "soul-hiphop": "Soul Hip-Hop",
         "french-house": "French House", "epic-cinematic": "Epic Cinematic"}


class StyleTransferParams(BaseModel):
    """Job type "style_transfer"."""

    file_id: str = Field(min_length=1, max_length=32)
    style: Style = "dark-trap"
    intensity: int = Field(default=60, ge=0, le=100)
    start_s: float = Field(default=0.0, ge=0.0)
    duration: float = Field(default=30.0, ge=10.0, le=60.0)
    mode: Literal["ai", "studio"] = "ai"
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class StyleTransferResult(BaseModel):
    output_file_id: str
    output_url: str
    original_file_id: str
    original_url: str
    title: str
    style: str
    intensity: int
    duration: float
    bpm: float
    key: str
    mode: str
    provider: str
    warnings: list[str] = []
    message: str = "Track restyled."


def reference_strength(intensity: int) -> float:
    """How closely Audio2Audio follows the original: 1.0 at intensity 0, 0.2 at 100."""
    return round(1.0 - intensity / 100 * 0.8, 3)


class StyleTransferService:
    def __init__(self, files: FileService, restyler: Restyler | None, *,
                 output_url: Callable[[str], str], audio_format: str = "mp3"):
        self.files = files
        self.restyler = restyler
        self.output_url = output_url
        self.audio_format = audio_format

    def check(self, params: StyleTransferParams, client_id: str | None = None) -> None:
        record = self.files.get(params.file_id)
        length = record.duration_s
        if length is not None:
            if length < MIN_INPUT_S:
                raise AppError("Pick a track at least 5 seconds long.", code="TOO_SHORT",
                               status_code=422)
            if params.start_s >= length - 1:
                raise AppError("The start time is past the end of the track.",
                               code="INVALID_PARAMS", status_code=400)

    def run(self, params: StyleTransferParams, ctx: JobContext) -> StyleTransferResult:
        self.check(params)
        ctx.progress(0.05, "reading the track")
        data = self.files.read_bytes(self.files.get(params.file_id))
        section = studio.stereo44(read_section(data, params.start_s,
                                               params.start_s + params.duration))
        if section.duration < MIN_INPUT_S:
            raise AppError("The selected section is too short.", code="TOO_SHORT",
                           status_code=422)
        ctx.progress(0.12, "finding tempo, key and chords")
        grid = studio.song_grid(section)

        warnings: list[str] = []
        styled, mode, provider = None, "studio", "studio"
        if params.mode == "ai" and self.restyler is not None:
            try:
                styled = self._ai(section, grid, params, ctx)
                mode, provider = "ai", self.restyler.name
            except AppError as exc:
                log.warning("style transfer AI failed: %s", exc)
                warnings.append(f"AI restyle skipped: {gpu_reason(exc)}. Used the studio "
                                "restyle instead.")
        elif params.mode == "ai":
            warnings.append("AI restyle is not configured here; used the studio restyle.")
        if styled is None:
            ctx.progress(0.4, "building the new arrangement")
            styled = self._studio(section, grid, params)

        ctx.progress(0.9, "mastering")
        styled = master(styled, -14.0, -1.0)
        fmt, slug = self.audio_format, params.style.replace("-", "_")
        out = self.files.save_audio(encode(styled, fmt), ext=fmt, kind="output",
                                    filename=f"automix_style_{slug}.{fmt}",
                                    client_id=ctx.client_id)
        original = self.files.save_audio(encode(master(section, -14.0, -1.0), fmt), ext=fmt,
                                         kind="output", filename=f"automix_original.{fmt}",
                                         client_id=ctx.client_id)
        return StyleTransferResult(
            output_file_id=out.id, output_url=self.output_url(out.id),
            original_file_id=original.id, original_url=self.output_url(original.id),
            title=f"{NAMES[params.style]} restyle", style=params.style,
            intensity=params.intensity, duration=round(styled.duration, 3),
            bpm=round(grid.bpm, 2), key=grid.key_name, mode=mode, provider=provider,
            warnings=warnings)

    def _ai(self, section: Audio, grid: studio.Grid, params: StyleTransferParams,
            ctx: JobContext) -> Audio:
        assert self.restyler is not None
        caption = f"{CAPTIONS[params.style]}, {round(grid.bpm)} BPM, {grid.key_name}"
        ctx.progress(0.2, "restyling on the free GPU")
        audio, ext = self.restyler.restyle(encode(section, "mp3"), "mp3", caption,
                                           section.duration,
                                           reference_strength(params.intensity), params.seed)
        ctx.progress(0.85, "restyled")
        return studio.stereo44(decode(audio, ext))

    def _studio(self, section: Audio, grid: studio.Grid, params: StyleTransferParams) -> Audio:
        genre, instrument = BACKINGS[params.style]
        amount = params.intensity / 100
        bars = max(1, math.ceil((section.duration - grid.start) / grid.bar_s))
        backing = render(studio.build_backing(grid, genre, instrument, bars))
        original = _colour(section.samples, params.style, grid, amount)
        # make room for the new drums and bass as intensity rises
        if amount > 0:
            original = apply_sos(original, shelf(synth.SR, 160.0, -9.0 * amount, "low"))
        out = original * (1.0 - 0.55 * amount)
        studio.place(out, backing, grid.start, 0.25 + 0.75 * amount)
        return Audio(out.astype(np.float32), synth.SR)


def _colour(x: np.ndarray, style: str, grid: studio.Grid, amount: float) -> np.ndarray:
    """Give the original the style's tone before blending."""
    if style == "dark-trap":
        return apply_sos(x, shelf(synth.SR, 5000.0, -6.0 * amount, "high"))
    if style == "soul-hiphop":
        warm = np.stack([synth._filter(x[:, c], "lowpass", 9000 - 4500 * amount)
                         for c in range(2)], 1)
        return np.tanh(warm * (1 + amount)) / (1 + amount) ** 0.5
    if style == "french-house":
        filtered = np.stack([synth._filter(x[:, c], "highpass", 60 + 240 * amount)
                             for c in range(2)], 1)
        return studio.pump(filtered, grid.bpm, grid.start, 0.6 * amount)
    return synth.reverb(x, seconds=2.8, wet=0.35 * amount)  # epic-cinematic
