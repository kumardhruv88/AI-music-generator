"""Voice-to-beat job (F06): record an idea, get a beat built around it.

Two modes:
  sketch  free and instant on the API server: the transcribed idea, played on the chosen
          instrument with genre drums, chords fitted to the melody and a bass line.
  ai      ACE-Step produces a full instrumental in the idea's key and tempo; the user's
          melody (or groove) is laid on top, locked to the generated track's own beat grid.
          If generation is unavailable (quota, outage) the job falls back to the sketch.
Both return the mastered audio and a MIDI file of the idea and arrangement.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from automix.analysis.rhythm import SR as RHYTHM_SR
from automix.analysis.rhythm import analyse_rhythm
from automix.analysis.tonal import NOTES, detect_key
from automix.audio.features import prepare
from automix.audio.io import Audio, decode, encode, resample, to_mono, trim
from automix.audio.levels import master
from automix.beat import synth
from automix.beat.arrange import Arrangement, arrange, render
from automix.beat.midi import to_midi
from automix.beat.transcribe import STEPS_PER_BAR, Sketch, transcribe
from automix.errors import AppError
from automix.jobs import JobContext
from automix.music.schemas import GenerateParams
from automix.music.service import MusicService
from automix.storage import FileService

log = logging.getLogger(__name__)

MAX_INPUT_S = 30.0
MIN_INPUT_S = 1.5

GENRE_CAPTIONS = {
    "trap": "dark trap beat, booming 808 bass, crisp hi-hat rolls, hard snare",
    "lofi": "chill lo-fi hip hop beat, dusty drums, warm keys, vinyl texture",
    "synthwave": "80s retro synthwave, gated drums, analog synth arpeggios, neon pads",
    "techno": "underground techno, driving four-on-the-floor kick, hypnotic synths",
}
INSTRUMENT_CAPTIONS = {
    "synth": "deep synth bass lead",
    "piano": "grand piano melody",
    "drums": "drums and percussion only",
    "ambient": "lush ambient pads",
}


class VoiceToBeatParams(BaseModel):
    """Job type "voice_to_beat"."""

    file_id: str = Field(min_length=1, max_length=32)
    instrument: Literal["synth", "piano", "drums", "ambient"] = "synth"
    genre: Literal["trap", "lofi", "synthwave", "techno"] = "trap"
    bpm: int = Field(default=120, ge=60, le=180)
    mode: Literal["ai", "sketch"] = "ai"
    input_type: Literal["auto", "melodic", "percussive"] = "auto"


class SketchNote(BaseModel):
    note: str
    midi: int
    step: int
    steps: int


class VoiceToBeatResult(BaseModel):
    output_file_id: str
    output_url: str
    midi_file_id: str
    midi_url: str
    title: str
    duration: float
    bpm: float
    performed_bpm: float
    genre: str
    instrument: str
    key: str
    input_type: str
    mode: str
    provider: str
    notes: list[SketchNote] = []
    hits: int = 0
    bars: int
    warnings: list[str] = []
    message: str = "Beat created from your idea."


def note_name(midi: int) -> str:
    return f"{NOTES[midi % 12]}{midi // 12 - 1}"


class VoiceToBeatService:
    def __init__(self, files: FileService, music: MusicService | None, *,
                 output_url: Callable[[str], str], audio_format: str = "mp3"):
        self.files = files
        self.music = music
        self.output_url = output_url
        self.audio_format = audio_format

    def check(self, params: VoiceToBeatParams, client_id: str | None = None) -> None:
        record = self.files.get(params.file_id)
        if record.duration_s is not None and record.duration_s < MIN_INPUT_S:
            raise AppError("Record at least 2 seconds of humming or beatboxing.",
                           code="TOO_SHORT", status_code=422)

    def run(self, params: VoiceToBeatParams, ctx: JobContext) -> VoiceToBeatResult:
        self.check(params)
        ctx.progress(0.05, "listening to your idea")
        audio = decode(self.files.read_bytes(self.files.get(params.file_id)))
        audio = trim(audio, 0.0, MAX_INPUT_S)
        voice = _trim_silence(prepare(audio))
        if voice.size < MIN_INPUT_S * 16000 * 0.5:
            raise AppError("We couldn't hear anything in that recording. Try again closer to "
                           "the mic.", code="NO_AUDIO", status_code=422)
        force = None if params.input_type == "auto" else params.input_type
        sketch = transcribe(voice, params.bpm, force=force)
        if not sketch.notes and not sketch.hits:
            raise AppError("No melody or rhythm found. Hum a clear tune or beatbox a pattern.",
                           code="NOTHING_DETECTED", status_code=422)
        ctx.progress(0.15, f"heard a {sketch.kind} idea in {sketch.key_name}")

        warnings: list[str] = []
        mix, arr, provider = None, None, "sketch"
        if params.mode == "ai" and self.music is not None:
            try:
                mix, arr, provider = self._produce(sketch, params, ctx)
            except AppError as exc:
                log.warning("voice-to-beat AI production failed: %s", exc)
                warnings.append(f"AI production unavailable ({exc.detail}); rendered the "
                                "studio arrangement instead.")
        if mix is None:
            ctx.progress(0.5, "arranging")
            arr = arrange(sketch, genre=params.genre, instrument=params.instrument,
                          bpm=float(params.bpm))
            ctx.progress(0.65, "rendering instruments")
            mix = render(arr)

        ctx.progress(0.9, "mastering")
        mastered = master(Audio(mix, synth.SR), -14.0, -1.0)
        fmt = self.audio_format
        title = f"{params.genre}_{params.instrument}_{round(arr.bpm)}bpm"
        stored = self.files.save_audio(encode(mastered, fmt), ext=fmt, kind="output",
                                       filename=f"automix_voice_to_beat_{title}.{fmt}",
                                       client_id=ctx.client_id)
        midi = self.files.save_audio(to_midi(arr), ext="mid", kind="output",
                                     filename=f"automix_{title}.mid", client_id=ctx.client_id)
        return VoiceToBeatResult(
            output_file_id=stored.id, output_url=self.output_url(stored.id),
            midi_file_id=midi.id, midi_url=self.output_url(midi.id),
            title=f"AI_{title}", duration=round(mastered.duration, 3),
            bpm=round(arr.bpm, 2), performed_bpm=sketch.performed_bpm, genre=params.genre,
            instrument=params.instrument, key=f"{NOTES[arr.tonic]} {arr.mode}",
            input_type=sketch.kind, mode="ai" if provider != "sketch" else "sketch",
            provider=provider,
            notes=[SketchNote(note=note_name(n.midi), midi=n.midi, step=n.step, steps=n.steps)
                   for n in sketch.notes],
            hits=len(sketch.hits), bars=arr.bars, warnings=warnings)

    # ── AI production ──────────────────────────────────────────────────────────────────

    def _produce(self, sketch: Sketch, params: VoiceToBeatParams,
                 ctx: JobContext) -> tuple[np.ndarray, Arrangement, str]:
        assert self.music is not None
        bar_s = 240.0 / params.bpm
        bars = 16 if 16 * bar_s <= 45 else 8
        duration = float(min(60.0, max(15.0, bars * bar_s + 2 * bar_s)))
        caption = (f"{GENRE_CAPTIONS[params.genre]}, {INSTRUMENT_CAPTIONS[params.instrument]}, "
                   f"in {sketch.key_name}, {params.bpm} BPM")
        ctx.progress(0.2, "producing the backing track")
        generated = self.music.generate(
            GenerateParams(prompt=caption, duration=duration, bpm=params.bpm,
                           key=sketch.key_name, instrumental=True, enhance_prompt=False),
            _Scaled(ctx, 0.2, 0.75), title="voice_to_beat_backing")

        ctx.progress(0.78, "locking your idea to the groove")
        backing = decode(self.files.read_bytes(self.files.get(generated.output_file_id)))
        backing = resample(backing, synth.SR)
        if backing.channels == 1:
            backing = Audio(np.repeat(backing.samples, 2, axis=1), synth.SR)
        mono = resample(to_mono(backing), RHYTHM_SR).samples[:, 0]
        rhythm = analyse_rhythm(mono)
        bpm = _closest(params.bpm, rhythm.bpm, rhythm.bpm_alternative)
        start = (rhythm.downbeat_times or rhythm.beat_times or [0.0])[0]

        overlay_sketch = sketch
        key = detect_key(mono)
        tonic, mode = sketch.tonic, sketch.mode
        if key is not None and sketch.notes:
            key_pc = NOTES.index(key.tonic)
            shift = (key_pc - sketch.tonic + 6) % 12 - 6  # smallest move to the track's key
            overlay_sketch = _transpose(sketch, shift)
            tonic, mode = key_pc, key.mode

        room = backing.duration - start
        fit_bars = max(1, int(room / (240.0 / bpm)))
        overlay = arrange(overlay_sketch, genre=params.genre, instrument=params.instrument,
                          bpm=bpm)
        overlay = _only_idea(overlay, overlay_sketch, fit_bars, tonic, mode)
        layer = render(overlay)
        out = backing.samples.astype(np.float32) * 0.85
        offset = int(start * synth.SR)
        n = min(len(layer), len(out) - offset)
        if n > 0:
            out[offset:offset + n] += layer[:n] * 0.9
        return out, overlay, generated.provider


class _Scaled:
    def __init__(self, ctx: JobContext, lo: float, hi: float):
        self.job_id, self.client_id = ctx.job_id, ctx.client_id
        self.progress = lambda p, stage: ctx.progress(lo + (hi - lo) * max(0, min(1, p)), stage)


def _closest(target: float, *candidates: float) -> float:
    valid = [c for c in candidates if c and c > 0]
    return min(valid, key=lambda c: abs(np.log2(c / target))) if valid else float(target)


def _trim_silence(x: np.ndarray, sr: int = 16000, db: float = -45.0) -> np.ndarray:
    """Drop leading/trailing silence (the click of the record button, the pause before)."""
    hop = 160
    n = len(x) // hop
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))
    loud = np.flatnonzero(20 * np.log10(np.maximum(rms, 1e-9)) > db)
    if loud.size == 0:
        return x[:0]
    return x[max(0, loud[0] * hop - sr // 50): min(len(x), (loud[-1] + 1) * hop + sr // 10)]


def _transpose(sketch: Sketch, semitones: int) -> Sketch:
    notes = [replace(n, midi=n.midi + semitones) for n in sketch.notes]
    return replace(sketch, notes=notes, tonic=(sketch.tonic + semitones) % 12)


def _only_idea(arr: Arrangement, sketch: Sketch, bars: int, tonic: int,
               mode: str) -> Arrangement:
    """Keep just the user's idea (melody, or their drum groove) over the AI backing."""
    limit = bars * STEPS_PER_BAR
    arr.bars = min(arr.bars, bars)
    arr.tonic, arr.mode = tonic, mode
    arr.chords, arr.bass = [], []
    if sketch.notes and arr.instrument != "drums":
        arr.drums = []
        arr.lead = [e for e in arr.lead if e.step < limit]
    else:
        arr.lead = []
        arr.drums = [d for d in arr.drums if d[0] < limit and d[1] in ("kick", "snare")]
    return arr
