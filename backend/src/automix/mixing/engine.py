"""DJ mix renderer (F03): plan -> stretch B's overlap -> bar-synced EQ transition -> master.

Output timeline: A[0 : exit] + overlap(A[exit : exit+T], B stretched to T) + B[rest] at its own
tempo. Only the overlap is stretched, so B "snaps" back to its own tempo on a phrase boundary,
which keeps the render cheap enough for a free 0.1-CPU server.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from automix.analysis.service import AnalysisService
from automix.audio.io import Audio, conform, decode, encode
from automix.audio.levels import lufs, master
from automix.errors import AppError
from automix.jobs import JobContext
from automix.mixing.dsp import pan, split_bands, tone, wsola
from automix.mixing.planner import MixPlan, TrackInfo, plan_mix
from automix.storage import FileService

SR = 44100
PRE_GAIN_LUFS = -16.0
ALIGN_SEARCH_S = 0.02  # refine B's entry by up to +-20 ms against A's onsets


class MixParams(BaseModel):
    """Job type "mix" (also the legacy POST /mix body)."""

    model_config = ConfigDict(extra="ignore")
    file_id_a: str = Field(min_length=1, max_length=32)
    file_id_b: str = Field(min_length=1, max_length=32)
    crossfade_duration: float = Field(default=8.0, ge=0.5, le=30.0)
    bass_boost: float = Field(default=0.0, ge=0.0, le=1.0)
    brightness: float = Field(default=0.0, ge=0.0, le=1.0)
    vocal_boost: float = Field(default=0.0, ge=0.0, le=1.0)
    pan_a: float = Field(default=0.0, ge=-1.0, le=1.0)
    pan_b: float = Field(default=0.0, ge=-1.0, le=1.0)
    eq_transition: bool = True


class MixResult(BaseModel):
    output_file_id: str
    output_url: str
    duration: float
    bpm_a: float
    bpm_b: float
    target_bpm: float
    key_a: str | None = None
    key_b: str | None = None
    key_compatible: bool | None = None
    transition: dict
    warnings: list[str] = []
    message: str = "Mix complete."


def _section(x: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    return x[max(0, round(start_s * SR)): max(0, round(end_s * SR))]


def _fit(x: np.ndarray, frames: int) -> np.ndarray:
    if x.shape[0] >= frames:
        return x[:frames]
    return np.concatenate([x, np.zeros((frames - x.shape[0], x.shape[1]), np.float32)])


def _onset_env(x: np.ndarray, hop: int = 64) -> np.ndarray:
    mono = np.abs(x.mean(axis=1))
    env = mono[: mono.size // hop * hop].reshape(-1, hop).max(axis=1)
    return np.maximum(0.0, np.diff(env, prepend=env[:1]))


def _align(a_seg: np.ndarray, b_seg: np.ndarray, hop: int = 64) -> int:
    """Samples to delay B (positive) so its onsets line up with A's, within +-20 ms."""
    ea, eb = _onset_env(a_seg, hop), _onset_env(b_seg, hop)
    n = min(ea.size, eb.size)
    if n < 8 or not ea[:n].any() or not eb[:n].any():
        return 0
    lags = int(ALIGN_SEARCH_S * SR / hop)
    scores = [float(np.dot(ea[max(0, k): n + min(0, k)], eb[max(0, -k): n - max(0, k)]))
              for k in range(-lags, lags + 1)]
    return (int(np.argmax(scores)) - lags) * hop


def _own(audio: Audio, consume: bool) -> np.ndarray:
    x = conform(audio, SR, 2).samples
    if consume and x.dtype == np.float32 and x.flags.writeable:
        return x
    return np.array(x, dtype=np.float32)


def render_mix(a: Audio, b: Audio, plan: MixPlan, params: MixParams, *,
               consume: bool = False) -> np.ndarray:
    """consume=True lets the renderer reuse (overwrite) a's and b's sample buffers instead of
    copying them: the free server has 512 MB, and two decoded tracks are ~90 MB."""
    xa, xb = _own(a, consume), _own(b, consume)
    # loudness-match before mixing so neither deck jumps out
    xa *= np.float32(10 ** ((PRE_GAIN_LUFS - lufs(Audio(xa, SR))) / 20))
    xb *= np.float32(10 ** ((PRE_GAIN_LUFS - lufs(Audio(xb, SR))) / 20))
    knobs = {"bass": params.bass_boost, "brightness": params.brightness,
             "vocal": params.vocal_boost}
    xa, xb = pan(tone(xa, SR, **knobs), params.pan_a), pan(tone(xb, SR, **knobs), params.pan_b)

    t_frames = round(plan.transition_s * SR)
    exit_i = round(plan.a_exit_s * SR)
    head = xa[:exit_i]
    a_over = _fit(xa[exit_i: exit_i + t_frames], t_frames)

    # B's overlap: stretch to A's tempo (feed a little extra so WSOLA's tail is complete)
    pad_src = 4096
    b_src = _section(xb, plan.b_entry_s, plan.b_entry_s + plan.b_overlap_src_s)
    b_extra = _section(xb, plan.b_entry_s + plan.b_overlap_src_s,
                       plan.b_entry_s + plan.b_overlap_src_s + pad_src / SR)
    stretched = wsola(np.concatenate([b_src, b_extra]), plan.stretch_ratio)
    b_over = _fit(stretched, t_frames)
    if plan.beatmatched:
        shift = _align(a_over, b_over)
        if shift > 0:
            b_over = np.concatenate([np.zeros((shift, 2), np.float32), b_over[:-shift]])
        elif shift < 0:
            b_over = _fit(b_over[-shift:], t_frames)
    b_rest = xb[round((plan.b_entry_s + plan.b_overlap_src_s) * SR):]

    ramp = np.linspace(0.0, 1.0, t_frames, dtype=np.float32)[:, None]
    fade_out, fade_in = np.cos(ramp * np.pi / 2), np.sin(ramp * np.pi / 2)  # equal power
    if params.eq_transition and plan.beatmatched and plan.bars >= 1:
        # Bass swap: only one kick drum at a time. A's lows hand over to B's in one beat at
        # the middle of the transition (on a bar line), mids/highs crossfade throughout.
        a_low, a_high = split_bands(a_over, SR)
        b_low, b_high = split_bands(b_over, SR)
        beat = round(60.0 / plan.target_bpm * SR)
        mid = (plan.bars // 2) * 4 * beat if plan.bars >= 2 else t_frames // 2
        swap = np.clip((np.arange(t_frames) - mid) / max(1, beat), 0.0, 1.0)[:, None]
        swap = swap.astype(np.float32)
        overlap = (a_high * fade_out + b_high * fade_in
                   + a_low * (1.0 - swap) + b_low * swap)
    else:
        overlap = a_over * fade_out + b_over * fade_in
    return np.concatenate([head, overlap.astype(np.float32), b_rest])


class MixService:
    def __init__(self, files: FileService, analysis: AnalysisService, *,
                 output_url: Callable[[str], str], audio_format: str = "mp3",
                 max_track_s: float = 480.0):
        self.files = files
        self.analysis = analysis
        self.output_url = output_url
        self.audio_format = audio_format
        self.max_track_s = max_track_s

    def check(self, params: MixParams, client_id: str | None = None) -> None:
        if params.file_id_a == params.file_id_b:
            raise AppError("Pick two different tracks to mix.", code="INVALID_PARAMS",
                           status_code=422)
        for file_id in (params.file_id_a, params.file_id_b):
            record = self.files.get(file_id)
            if record.duration_s and record.duration_s > self.max_track_s:
                raise AppError(f"Tracks can be at most {self.max_track_s / 60:.0f} minutes for "
                               "mixing.", code="TOO_LONG", status_code=422)

    def mix(self, params: MixParams, ctx: JobContext) -> MixResult:
        self.check(params)
        ctx.progress(0.05, "analysing track A")
        info_a = self.analysis.analyze(params.file_id_a)
        ctx.progress(0.25, "analysing track B")
        info_b = self.analysis.analyze(params.file_id_b)
        plan = plan_mix(TrackInfo.from_analysis(info_a), TrackInfo.from_analysis(info_b),
                        params.crossfade_duration)
        ctx.progress(0.45, "beat-matching")
        a = decode(self.files.read_bytes(self.files.get(params.file_id_a)))
        b = decode(self.files.read_bytes(self.files.get(params.file_id_b)))
        mixed = render_mix(a, b, plan, params, consume=True)
        del a, b
        ctx.progress(0.85, "mastering")
        mastered = master(Audio(mixed, SR), -14.0, -1.0)
        del mixed
        fmt = self.audio_format
        stored = self.files.save_audio(encode(mastered, fmt), ext=fmt, kind="output",
                                       filename=f"automix_mix.{fmt}", client_id=ctx.client_id)
        return MixResult(
            output_file_id=stored.id, output_url=self.output_url(stored.id),
            duration=round(mastered.duration, 3), bpm_a=info_a["bpm"], bpm_b=info_b["bpm"],
            target_bpm=plan.target_bpm, key_a=info_a.get("key"), key_b=info_b.get("key"),
            key_compatible=plan.key_compatible, transition=plan.to_dict(),
            warnings=plan.warnings)
