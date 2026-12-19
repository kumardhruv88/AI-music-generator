"""Build a full beat around a voice sketch: genre drums, harmony that fits the melody, bass.

The user's idea stays the hero: a hummed melody is played on the chosen instrument exactly as
quantised; chords are picked bar by bar to agree with it; a beatboxed groove replaces the
genre's kick / snare / hat pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from automix.beat import synth
from automix.beat.transcribe import STEPS_PER_BAR, Sketch

GENRES = ("trap", "lofi", "synthwave", "techno")
INSTRUMENTS = ("synth", "piano", "drums", "ambient")
MAX_SECONDS = 40.0


@dataclass(frozen=True)
class Style:
    kick: tuple[float, ...]
    snare: tuple[float, ...]
    hats: tuple[float, ...]
    open_hats: tuple[float, ...] = ()
    clap: bool = False
    swing: float = 0.5  # 0.5 = straight; > 0.5 delays the off-16ths
    bass: str = "synth"  # "808" | "synth"
    bass_steps: tuple[float, ...] = (0, 8)
    chords: bool = True
    lowpass: float | None = None
    crackle: bool = False
    reverb: float = 0.2


STYLES: dict[str, Style] = {
    "trap": Style(kick=(0, 7, 10), snare=(8,), hats=(*range(0, 14, 2), 14, 14.5, 15, 15.5),
                  bass="808", bass_steps=(0, 7, 10), chords=False, reverb=0.18),
    "lofi": Style(kick=(0, 7, 10), snare=(4, 12), hats=tuple(range(0, 16, 2)), swing=0.6,
                  bass="synth", bass_steps=(0, 7, 10), lowpass=6500.0, crackle=True,
                  reverb=0.3),
    "synthwave": Style(kick=(0, 4, 8, 12), snare=(4, 12), hats=(2, 6, 10, 14),
                       bass="synth", bass_steps=tuple(range(0, 16, 2)), reverb=0.32),
    "techno": Style(kick=(0, 4, 8, 12), snare=(), hats=tuple(range(0, 16)),
                    open_hats=(2, 6, 10, 14), clap=True, bass="synth",
                    bass_steps=(2, 6, 10, 14), chords=False, reverb=0.22),
    # backing styles for style transfer / remix (not offered by voice-to-beat)
    "boombap": Style(kick=(0, 3, 10), snare=(4, 12), hats=tuple(range(0, 16, 2)), swing=0.58,
                     bass="synth", bass_steps=(0, 3, 10), lowpass=7000.0, crackle=True,
                     reverb=0.25),
    "house": Style(kick=(0, 4, 8, 12), snare=(), hats=(2, 6, 10, 14), open_hats=(2, 6, 10, 14),
                   clap=True, bass="synth", bass_steps=(2, 6, 10, 14), reverb=0.25),
    "cinematic": Style(kick=(0, 10), snare=(8,), hats=(), bass="808", bass_steps=(0,),
                       reverb=0.45),
    "acoustic": Style(kick=(0, 10), snare=(4, 12), hats=tuple(range(0, 16, 2)), swing=0.55,
                      bass="synth", bass_steps=(0, 8), lowpass=9000.0, reverb=0.3),
}

# lead register centre per instrument (MIDI)
CENTRE = {"synth": 40, "piano": 67, "ambient": 62}

# diatonic triads as (degree root offset in scale, preference); tonic first
_PROGRESSIONS = {"minor": (0, 5, 2, 6), "major": (0, 4, 5, 3)}  # i-VI-III-VII / I-V-vi-IV
_PREFERENCE = {"minor": (0, 5, 3, 4, 2, 6, 1), "major": (0, 4, 3, 5, 1, 2, 6)}


@dataclass
class Event:
    step: float
    steps: float
    midi: int
    velocity: int = 96


@dataclass
class Arrangement:
    bpm: float
    bars: int
    genre: str
    instrument: str
    tonic: int
    mode: str
    lead: list[Event] = field(default_factory=list)
    bass: list[Event] = field(default_factory=list)
    chords: list[Event] = field(default_factory=list)
    drums: list[tuple[float, str, int]] = field(default_factory=list)  # step, kind, velocity
    chord_roots: list[int] = field(default_factory=list)

    @property
    def sixteenth(self) -> float:
        return 60.0 / self.bpm / 4

    @property
    def duration(self) -> float:
        return self.bars * STEPS_PER_BAR * self.sixteenth


def _scale(mode: str) -> tuple[int, ...]:
    return (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10)


def triad(tonic: int, mode: str, degree: int) -> tuple[int, int, int]:
    s = _scale(mode)
    return tuple((tonic + s[(degree + i) % 7]) % 12 for i in (0, 2, 4))  # type: ignore[return-value]


def choose_chords(sketch: Sketch, bars: int) -> list[int]:
    """One scale degree per bar: the triad that covers most of that bar's melody."""
    if not sketch.notes:
        prog = _PROGRESSIONS[sketch.mode]
        return [prog[b % len(prog)] for b in range(bars)]
    degrees = []
    for b in range(bars):
        lo, hi = b * STEPS_PER_BAR, (b + 1) * STEPS_PER_BAR
        weight = np.zeros(12)
        for n in sketch.notes:
            overlap = min(hi, n.step + n.steps) - max(lo, n.step)
            if overlap > 0:
                weight[n.midi % 12] += overlap * (1.5 if n.step == lo else 1.0)
        if weight.sum() == 0:
            degrees.append(degrees[-1] if degrees else 0)
            continue
        scores = []
        for rank, degree in enumerate(_PREFERENCE[sketch.mode]):
            covered = sum(weight[pc] for pc in triad(sketch.tonic, sketch.mode, degree))
            scores.append((covered - 0.01 * rank, degree))
        degrees.append(max(scores)[1])
    return degrees


def _fit_register(midis: list[int], centre: int) -> int:
    """Octave shift that puts the melody's median near the instrument's centre."""
    if not midis:
        return 0
    return round((centre - float(np.median(midis))) / 12) * 12


def arrange(sketch: Sketch, *, genre: str, instrument: str, bpm: float) -> Arrangement:
    style = STYLES[genre]
    phrase = max(1, sketch.bars)
    bar_s = 60.0 / bpm * 4
    total = 16 if 16 * bar_s <= MAX_SECONDS else 8
    total = max(total, phrase)
    while total * bar_s > MAX_SECONDS + 1e-6 and total > phrase:
        total //= 2
    intro = 2 if total >= 16 and sketch.kind == "melodic" else 0
    rng = np.random.default_rng(11)

    arr = Arrangement(bpm=bpm, bars=total, genre=genre, instrument=instrument,
                      tonic=sketch.tonic, mode=sketch.mode)
    degrees = choose_chords(sketch, phrase)
    arr.chord_roots = [triad(sketch.tonic, sketch.mode, degrees[b % phrase])[0]
                       for b in range(total)]

    def vel(base: int) -> int:
        return int(np.clip(base + rng.integers(-8, 9), 1, 127))

    # lead: the user's melody, looped
    if instrument != "drums" and sketch.notes:
        shift = _fit_register([n.midi for n in sketch.notes], CENTRE[instrument])
        for rep in range(total // phrase):
            for n in sketch.notes:
                arr.lead.append(Event(rep * phrase * STEPS_PER_BAR + n.step, n.steps,
                                      n.midi + shift, vel(n.velocity)))

    user_line_is_bass = instrument == "synth" and bool(sketch.notes)
    for bar in range(total):
        base = bar * STEPS_PER_BAR
        root = arr.chord_roots[bar]
        drums_on = bar >= intro
        # harmony
        wants_chords = instrument != "drums" and (style.chords or not sketch.notes
                                                 or instrument == "ambient")
        if wants_chords:
            tri = triad(sketch.tonic, sketch.mode, degrees[bar % phrase])
            root_m = 60 + tri[0] - (12 if tri[0] > 6 else 0)  # close voicing around middle C
            for pc in tri:
                arr.chords.append(Event(base, STEPS_PER_BAR, root_m + (pc - tri[0]) % 12, 70))
        # bass
        if instrument != "drums" and not user_line_is_bass and drums_on:
            bass_midi = 33 + (root - 33) % 12
            for s in style.bass_steps:
                arr.bass.append(Event(base + s, 3 if style.bass == "808" else 2, bass_midi,
                                      vel(100)))
        # drums
        if not drums_on:
            continue
        user_hits = sketch.hits
        if user_hits:
            for h in user_hits:
                if h.step // STEPS_PER_BAR == bar % phrase:
                    arr.drums.append((base + h.step % STEPS_PER_BAR, h.kind,
                                      vel(int(70 + 50 * h.strength))))
            if not any(h.kind == "hat" for h in user_hits):
                arr.drums.extend((base + s, "hat", vel(60)) for s in style.hats)
        else:
            if instrument == "drums" and sketch.notes:
                median = np.median([n.midi for n in sketch.notes])
                for n in sketch.notes:
                    if n.step // STEPS_PER_BAR == bar % phrase:
                        kind = "kick" if n.midi <= median else "snare"
                        arr.drums.append((base + n.step % STEPS_PER_BAR, kind, vel(105)))
            else:
                arr.drums.extend((base + s, "kick", vel(115)) for s in style.kick)
                arr.drums.extend((base + s, "snare", vel(105)) for s in style.snare)
            arr.drums.extend((base + s, "hat", vel(55 if genre == "techno" else 70))
                             for s in style.hats)
        arr.drums.extend((base + s, "open_hat", vel(70)) for s in style.open_hats)
        if style.clap:
            arr.drums.extend((base + s, "clap", vel(95)) for s in (4, 12))
    return arr


# ── rendering ─────────────────────────────────────────────────────────────────────────────


def _time(arr: Arrangement, step: float, swing: float) -> float:
    t = step * arr.sixteenth
    if swing != 0.5 and float(step).is_integer() and int(step) % 2 == 1:
        t += (swing - 0.5) * 2 * arr.sixteenth
    return t


def _place(bus: np.ndarray, sound: np.ndarray, at_s: float, gain: float) -> None:
    i = int(at_s * synth.SR)
    if i >= len(bus):
        return
    n = min(len(sound), len(bus) - i)
    bus[i:i + n] += sound[:n] * gain


def render(arr: Arrangement) -> np.ndarray:
    """Arrangement -> stereo float32 at synth.SR (unmastered)."""
    style = STYLES[arr.genre]
    length = int((arr.duration + 2.5) * synth.SR)
    drums = np.zeros(length)
    hats = np.zeros(length)
    bass = np.zeros(length)
    lead = np.zeros(length)
    chords = np.zeros(length)

    voices: dict[tuple, np.ndarray] = {}

    def voice(fn, midi: int, gate: float) -> np.ndarray:
        """Notes repeat every phrase: synthesise each (voice, pitch, length) once."""
        key = (fn.__name__, midi, round(gate, 3))
        if key not in voices:
            voices[key] = fn(midi, gate)
        return voices[key]

    cache: dict[str, np.ndarray] = {
        "kick": synth.kick(), "snare": synth.snare(), "clap": synth.clap(),
        "hat": synth.hat(), "open_hat": synth.hat(open_=True)}
    for step, kind, velocity in arr.drums:
        g = velocity / 127
        target = hats if kind in ("hat", "open_hat") else drums
        _place(target, cache[kind], _time(arr, step, style.swing), g)

    for e in arr.bass:
        gate = e.steps * arr.sixteenth
        sound = (voice(synth.bass_808, e.midi, gate) if style.bass == "808"
                 else voice(synth.synth_bass, e.midi, gate * 0.9))
        _place(bass, sound, _time(arr, e.step, style.swing), e.velocity / 127)

    voice_fn = synth.VOICES.get(arr.instrument, synth.lead)
    for e in arr.lead:
        gate = max(0.08, e.steps * arr.sixteenth * 0.95)
        _place(lead, voice(voice_fn, e.midi, gate), _time(arr, e.step, style.swing),
               e.velocity / 127)

    chord_voice = synth.pad if arr.instrument in ("ambient", "synth", "drums") else (
        synth.piano if arr.genre == "lofi" or arr.instrument == "piano" else synth.pad)
    for e in arr.chords:
        gate = e.steps * arr.sixteenth * 0.98
        _place(chords, voice(chord_voice, e.midi, gate), e.step * arr.sixteenth,
               e.velocity / 127)

    def stereo(x: np.ndarray, position: float = 0.0) -> np.ndarray:
        angle = (position + 1) * np.pi / 4
        return np.stack([x * np.cos(angle), x * np.sin(angle)], 1) * np.sqrt(2)

    lead_level = 0.9 if arr.instrument != "synth" else 0.8
    mix = (stereo(drums) * 0.85 + stereo(hats, 0.25) * 0.6 + stereo(bass) * 0.75
           + synth.reverb(stereo(lead) * lead_level, wet=style.reverb)
           + synth.reverb(stereo(chords) * 0.45, seconds=2.2, wet=0.4))
    if style.crackle:
        mix += stereo(synth.crackle(length / synth.SR))[: len(mix)]
    if style.lowpass:
        mix = np.stack([synth._filter(mix[:, c], "lowpass", style.lowpass) for c in range(2)], 1)
    return mix.astype(np.float32)
