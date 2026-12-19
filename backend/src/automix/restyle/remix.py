"""Remix (F09): keep the vocal, replace everything under it with a new genre instrumental.

1. Separate the section into vocals + instrumental: a free ZeroGPU separator Space, or the
   on-server "lite" centre-channel extractor when the GPU quota is used up.
2. Read the song's tempo, first downbeat, key and chord per bar (chords from the instrumental).
3. Pick the genre's tempo; if it is within 15% of the song's (or its half/double reading) the
   vocal is time-stretched (WSOLA, pitch kept) to it, otherwise the song keeps its tempo.
4. New instrumental: ACE-Step text-to-music in the song's key and target tempo (ai), or the
   on-server arrangement engine following the song's own chords (studio).
5. Lock the vocal's first downbeat onto a downbeat of the instrumental, duck the music ~2 dB
   under the voice, master to -14 LUFS. Vocal and instrumental stems are returned too.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from automix.analysis.rhythm import SR as RHYTHM_SR
from automix.analysis.rhythm import analyse_rhythm
from automix.audio.io import Audio, decode, encode, read_section, resample, to_mono
from automix.audio.levels import master, normalize
from automix.beat import synth
from automix.beat.arrange import render
from automix.beat.service import _Scaled
from automix.errors import AppError
from automix.jobs import JobContext
from automix.mixing.dsp import wsola
from automix.music.schemas import GenerateParams
from automix.music.service import MusicService
from automix.restyle import studio
from automix.restyle.spaces import VocalSplitter, gpu_reason
from automix.storage import FileService

log = logging.getLogger(__name__)

Genre = Literal["synthwave", "lofi", "edm", "acoustic"]
MIN_INPUT_S = 8.0
MAX_STRETCH = 0.15

GENRE_BPM = {"edm": 128, "synthwave": 110, "lofi": 85, "acoustic": 75}
CAPTIONS = {
    "synthwave": "80s synthwave instrumental, analog synth bass, gated reverb drums, "
                 "shimmering arpeggios, neon pads",
    "lofi": "lo-fi hip hop instrumental, dusty swung drums, warm rhodes chords, vinyl crackle, "
            "mellow bass",
    "edm": "festival EDM instrumental, four-on-the-floor kick, supersaw chords, sidechained "
           "bass, big build",
    "acoustic": "acoustic instrumental, fingerpicked guitar, soft brushed drums, upright bass, "
                "warm piano",
}
# studio fallback: (arrange style, chord instrument)
BACKINGS = {"synthwave": ("synthwave", "ambient"), "lofi": ("lofi", "piano"),
            "edm": ("house", "synth"), "acoustic": ("acoustic", "piano")}
NAMES = {"synthwave": "Synthwave", "lofi": "Lo-Fi", "edm": "EDM", "acoustic": "Acoustic"}


class RemixParams(BaseModel):
    """Job type "remix"."""

    file_id: str = Field(min_length=1, max_length=32)
    genre: Genre = "synthwave"
    tempo_match: bool = True
    start_s: float = Field(default=0.0, ge=0.0)
    duration: float = Field(default=30.0, ge=10.0, le=60.0)
    mode: Literal["ai", "studio"] = "ai"


class RemixResult(BaseModel):
    output_file_id: str
    output_url: str
    vocals_url: str
    instrumental_url: str
    title: str
    genre: str
    bpm: float
    original_bpm: float
    tempo_matched: bool
    stretch: float
    key: str
    duration: float
    mode: str
    provider: str
    separation: str
    warnings: list[str] = []
    message: str = "Remix ready."


def target_tempo(song_bpm: float, alternative: float, genre_bpm: float,
                 tempo_match: bool) -> tuple[float, float, bool]:
    """-> (song tempo reading used, new tempo, matched). The reading is the song's tempo or its
    half/double alternative, whichever is closer to the genre's."""
    readings = [b for b in (song_bpm, alternative) if b and b > 0] or [genre_bpm]
    reading = min(readings, key=lambda b: abs(math.log(genre_bpm / b)))
    if tempo_match and abs(genre_bpm / reading - 1) <= MAX_STRETCH:
        return reading, float(genre_bpm), True
    return reading, reading, False


class RemixService:
    def __init__(self, files: FileService, music: MusicService | None,
                 splitter: VocalSplitter | None, *, output_url: Callable[[str], str],
                 audio_format: str = "mp3"):
        self.files = files
        self.music = music
        self.splitter = splitter
        self.output_url = output_url
        self.audio_format = audio_format

    def check(self, params: RemixParams, client_id: str | None = None) -> None:
        record = self.files.get(params.file_id)
        length = record.duration_s
        if length is not None:
            if length < MIN_INPUT_S:
                raise AppError("Pick a track at least 8 seconds long.", code="TOO_SHORT",
                               status_code=422)
            if params.start_s >= length - 1:
                raise AppError("The start time is past the end of the track.",
                               code="INVALID_PARAMS", status_code=400)

    def run(self, params: RemixParams, ctx: JobContext) -> RemixResult:
        self.check(params)
        ctx.progress(0.05, "reading the track")
        data = self.files.read_bytes(self.files.get(params.file_id))
        section = studio.stereo44(read_section(data, params.start_s,
                                               params.start_s + params.duration))
        if section.duration < MIN_INPUT_S:
            raise AppError("The selected section is too short.", code="TOO_SHORT",
                           status_code=422)
        warnings: list[str] = []

        vocals, instrumental, separation = self._separate(section, ctx, warnings)
        ctx.progress(0.35, "finding tempo, key and chords")
        grid = studio.song_grid(section, harmonic=instrumental)
        reading, bpm, matched = target_tempo(grid.bpm, grid.bpm_alternative,
                                             GENRE_BPM[params.genre], params.tempo_match)
        if params.tempo_match and not matched:
            warnings.append(f"The song's tempo ({round(reading)} BPM) is too far from "
                            f"{NAMES[params.genre]} ({GENRE_BPM[params.genre]} BPM) to "
                            "stretch cleanly, so the remix keeps the original tempo.")

        bed, bed_bpm, bed_downbeat, mode, provider = None, bpm, 0.0, "studio", "studio"
        vocal_s = section.duration * reading / bpm
        if params.mode == "ai" and self.music is not None:
            try:
                bed, bed_bpm, bed_downbeat, provider = self._ai_bed(params, grid.key_name, bpm,
                                                                    vocal_s, ctx)
                mode = "ai"
            except AppError as exc:
                log.warning("remix AI instrumental failed: %s", exc)
                warnings.append(f"AI instrumental skipped: {gpu_reason(exc)}. Built the "
                                "studio instrumental instead.")
        rate = bed_bpm / reading
        if abs(rate - 1) > MAX_STRETCH:
            rate = 1.0  # a generated track that missed its tempo: don't mangle the vocal
        voice_downbeat = grid.first_downbeat / rate
        bar = 240.0 / bed_bpm
        k = max(0, math.ceil((voice_downbeat - bed_downbeat) / bar - 1e-6))
        offset = max(0.0, bed_downbeat + k * bar - voice_downbeat)
        if bed is None:
            ctx.progress(0.55, "arranging the new instrumental")
            genre, instrument = BACKINGS[params.genre]
            bars = k + math.ceil(vocal_s / bar) + 2
            # bed bar k carries the song's first downbeat: shift the chord list to match
            first = 1 if grid.start < 0 else 0
            degrees = [grid.degrees[min(len(grid.degrees) - 1, max(0, b - k + first))]
                       for b in range(bars)]
            bed = render(studio.build_backing(replace(grid, degrees=degrees), genre,
                                              instrument, bars, bpm=bpm))

        ctx.progress(0.75, "matching the vocal to the groove")
        voice = wsola(vocals.samples, rate) if abs(rate - 1) > 1e-3 else vocals.samples

        ctx.progress(0.85, "mixing")
        length = min(len(bed), round((offset + len(voice) / synth.SR + bar) * synth.SR))
        music = normalize(Audio(bed[:length].astype(np.float32), synth.SR), -18.0, -3.0).samples
        lead = np.zeros_like(music)
        studio.place(lead, normalize(Audio(voice, synth.SR), -16.0, -3.0).samples, offset)
        mix = master(Audio(studio.duck(music, lead, 2.0) + lead, synth.SR), -14.0, -1.0)

        fmt, slug = self.audio_format, params.genre
        title = f"{NAMES[params.genre]} remix"
        out = self._save(mix, f"automix_remix_{slug}.{fmt}", ctx)
        vox = self._save(Audio(lead, synth.SR), f"automix_remix_{slug}_vocals.{fmt}", ctx)
        inst = self._save(Audio(music, synth.SR), f"automix_remix_{slug}_instrumental.{fmt}",
                          ctx)
        return RemixResult(
            output_file_id=out.id, output_url=self.output_url(out.id),
            vocals_url=self.output_url(vox.id), instrumental_url=self.output_url(inst.id),
            title=title, genre=params.genre, bpm=round(bed_bpm, 2),
            original_bpm=round(reading, 2), tempo_matched=abs(rate - 1) > 1e-3,
            stretch=round(rate, 4), key=grid.key_name, duration=round(mix.duration, 3),
            mode=mode, provider=provider, separation=separation, warnings=warnings)

    def _save(self, audio: Audio, filename: str, ctx: JobContext):
        fmt = self.audio_format
        return self.files.save_audio(encode(audio, fmt), ext=fmt, kind="output",
                                     filename=filename, client_id=ctx.client_id)

    def _separate(self, section: Audio, ctx: JobContext,
                  warnings: list[str]) -> tuple[Audio, Audio, str]:
        if self.splitter is not None:
            ctx.progress(0.1, "separating vocals on the free GPU")
            try:
                (vox, vext), (inst, iext) = self.splitter.split(encode(section, "mp3"), "mp3")
                return (studio.stereo44(decode(vox, vext)), studio.stereo44(decode(inst, iext)),
                        self.splitter.name)
            except AppError as exc:
                log.warning("remix separation failed: %s", exc)
                warnings.append(f"GPU vocal separation skipped: {gpu_reason(exc)}. Used the "
                                "lite on-server extractor, so some instruments may bleed "
                                "into the vocal.")
        ctx.progress(0.2, "extracting vocals")
        vox, inst = studio.extract_vocals(section)
        return vox, inst, "lite"

    def _ai_bed(self, params: RemixParams, key: str, bpm: float, vocal_s: float,
                ctx: JobContext) -> tuple[np.ndarray, float, float, str]:
        assert self.music is not None
        ctx.progress(0.4, "producing the new instrumental")
        duration = float(min(70.0, max(15.0, vocal_s + 4.0)))
        generated = self.music.generate(
            GenerateParams(prompt=f"{CAPTIONS[params.genre]}, in {key}", duration=duration,
                           bpm=round(bpm), key=key, instrumental=True, enhance_prompt=False),
            _Scaled(ctx, 0.4, 0.7), title=f"remix_{params.genre}_instrumental")
        bed = studio.stereo44(decode(self.files.read_bytes(
            self.files.get(generated.output_file_id))))
        rhythm = analyse_rhythm(resample(to_mono(bed), RHYTHM_SR).samples[:, 0])
        readings = [b for b in (rhythm.bpm, rhythm.bpm_alternative) if b and b > 0]
        bed_bpm = min(readings, key=lambda b: abs(math.log(b / bpm))) if readings else bpm
        if abs(bed_bpm / bpm - 1) > 0.04:
            bed_bpm = bpm  # trust the requested tempo over a shaky reading
        marks = rhythm.downbeat_times or rhythm.beat_times or [0.0]
        return bed.samples, float(bed_bpm), float(marks[0]), generated.provider
