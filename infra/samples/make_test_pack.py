"""Generate AutoMixAI's test audio pack: original, royalty-free tracks with known answers.

Every file is synthesised here from the app's own instruments (no samples, no copyrighted
music), so the expected BPM, key and chords are exact and you can check the app's answers.

    cd backend
    python ../infra/samples/make_test_pack.py            # writes ../test-pack/

Outputs WAV / MP3 / FLAC on purpose, to exercise every upload format.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from automix.audio import io as aio  # noqa: E402
from automix.audio.levels import master  # noqa: E402
from automix.beat import synth  # noqa: E402
from automix.beat.arrange import Event, render  # noqa: E402
from automix.restyle.studio import Grid, build_backing  # noqa: E402

SR = synth.SR
OUT = ROOT / "test-pack"
NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
CAMELOT = {("A", "minor"): "8A", ("E", "minor"): "9A", ("C", "major"): "8B",
           ("F", "minor"): "4A", ("G", "major"): "9B"}
PROG = {"minor": [0, 3, 5, 4], "major": [0, 3, 4, 0]}  # i-iv-VI-v / I-IV-V-I: tonic-heavy
SCALE = {"minor": (0, 2, 3, 5, 7, 8, 10), "major": (0, 2, 4, 5, 7, 9, 11)}


def track(genre: str, bpm: float, tonic: int, mode: str, seconds: float,
          lead: bool = True, instrument: str = "piano") -> np.ndarray:
    bars = int(np.ceil(seconds / (240 / bpm)))
    grid = Grid(bpm=bpm, bpm_alternative=bpm / 2, start=0.0, tonic=tonic, mode=mode,
                degrees=PROG[mode])
    arr = build_backing(grid, genre, instrument, bars)
    if lead:  # a simple original hook on chord tones, two bars long, repeated
        scale = SCALE[mode]
        hook = [(0, 4, 0), (4, 2, 2), (6, 2, 4), (8, 4, 2), (12, 4, 0),
                (16, 4, 4), (20, 2, 2), (22, 2, 1), (24, 8, 0)]  # starts and ends on the tonic
        for bar in range(0, bars - 1, 2):
            for step, length, degree in hook:
                midi = 72 + tonic - (12 if tonic > 6 else 0) + scale[degree % 7]
                arr.lead.append(Event(bar * 16 + step, length, midi, 84))
    mix = render(arr)[: int(seconds * SR)]
    return mix


def singer(melody: list[tuple[int, float, str]], bpm: float, sr: int = SR) -> np.ndarray:
    """A synthetic singing voice: glottal pulse train through vowel formants, with vibrato."""
    formants = {"a": (800, 1150, 2900), "o": (450, 800, 2830), "e": (400, 1700, 2600),
                "i": (300, 2200, 3000), "u": (325, 700, 2530)}
    rng = np.random.default_rng(3)
    parts = []
    for midi, beats, vowel in melody:
        d = beats * 60 / bpm
        n = int(d * sr)
        if midi < 0:
            parts.append(np.zeros(n))
            continue
        t = np.arange(n) / sr
        f0 = 440 * 2 ** ((midi - 69) / 12) * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * t)
                                              * np.minimum(1, t / 0.3))
        phase = np.cumsum(f0) / sr
        source = sum(np.sin(2 * np.pi * k * phase) / k for k in range(1, 40)
                     if k * f0.max() < sr / 2 - 500)
        voiced = sum(sosfilt(butter(2, (f * 0.85, f * 1.15), "bandpass", fs=sr, output="sos"),
                             source) * g for f, g in zip(formants[vowel], (1.0, 0.6, 0.25)))
        env = np.minimum(1, t / 0.04) * np.minimum(1, (d - t) / 0.08)
        breath = 0.004 * rng.standard_normal(n)
        parts.append((voiced * env + breath))
    x = np.concatenate(parts)
    return (x / (np.abs(x).max() + 1e-9) * 0.5).astype(np.float32)


def hum(bpm: float = 96) -> np.ndarray:
    """An original hummed melody in A minor: slightly flat, vibrato, breath, note gaps."""
    melody = [(69, 1), (72, 1), (76, 1.5), (74, .5), (72, 1), (71, 1), (69, 2),
              (72, 1), (74, 1), (76, 1), (77, 1), (76, 1.5), (71, .5), (69, 2)]
    rng = np.random.default_rng(0)
    parts = []
    for midi, beats in melody:
        d = beats * 60 / bpm
        t = np.arange(int(d * SR)) / SR
        f = 440 * 2 ** ((midi - 0.25 - 69) / 12) * (1 + 0.006 * np.sin(2 * np.pi * 5 * t))
        env = np.minimum(1, t / 0.02) * np.minimum(1, (d - t) / 0.05)
        tone = sum(np.sin(2 * np.pi * k * np.cumsum(f) / SR) / k for k in (1, 2, 3))
        parts.append(0.3 * tone * env + 0.003 * rng.standard_normal(len(t)))
    return np.concatenate(parts).astype(np.float32)


def beatbox(pattern: str = "khshkhsh" * 4, bpm: float = 92) -> np.ndarray:
    """Mouth-drum style kick / snare / hat hits (k / s / h), 8th notes."""
    rng = np.random.default_rng(1)

    def kick():
        t = np.arange(int(.15 * SR)) / SR
        return np.sin(2 * np.pi * np.cumsum(60 + 80 * np.exp(-t / .02)) / SR) * np.exp(-t / .05)

    def snare():
        t = np.arange(int(.12 * SR)) / SR
        noise = rng.standard_normal(len(t)) * np.exp(-t / .04) * 0.5
        return sosfilt(butter(2, (1500, 4000), "bandpass", fs=SR, output="sos"), noise)

    def hat():
        noise = rng.standard_normal(2200) * np.exp(-np.arange(2200) / 440) * 0.5
        return sosfilt(butter(4, 6000, "highpass", fs=SR, output="sos"), noise)

    step = 60 / bpm / 2
    out = np.zeros(int(len(pattern) * step * SR) + SR)
    for i, p in enumerate(pattern):
        s = {"k": kick, "s": snare, "h": hat}[p]()
        j = int(i * step * SR)
        out[j:j + len(s)] += s
    return (out / np.abs(out).max() * 0.6).astype(np.float32)


def save(name: str, x: np.ndarray, fmt: str, lufs: float = -14.0) -> Path:
    stereo = x if x.ndim == 2 else np.stack([x, x], 1)
    audio = master(aio.from_array(stereo.astype(np.float32), SR), lufs, -1.0)
    path = OUT / f"{name}.{fmt}"
    path.write_bytes(aio.encode(audio, fmt))
    return path


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = []

    def add(name, x, fmt, features, expect):
        p = save(name, x, fmt)
        rows.append((p.name, features, expect))
        print(f"  {p.name:42} {p.stat().st_size / 1e6:5.1f} MB")

    print(f"Writing {OUT}")
    add("01_house_124bpm_A-minor", track("house", 124, 9, "minor", 60), "wav",
        "Upload · AI Analysis · Mix (track A)",
        "124 BPM, A minor (Camelot 8A), electronic / dance, synth / piano")
    add("02_house_128bpm_E-minor", track("house", 128, 4, "minor", 60), "mp3",
        "Mix (track B) · MP3 upload",
        "128 BPM, E minor (9A): harmonic neighbour of 01, so the mix should beat-match "
        "(~3% stretch) and call the keys compatible")
    add("03_boombap_90bpm_C-major", track("boombap", 90, 0, "major", 50), "flac",
        "AI Analysis · FLAC upload · Style Transfer source",
        "90 BPM, C major (8B), swung boom-bap drums")
    add("04_trap_140bpm_F-minor", track("trap", 140, 5, "minor", 45, instrument="synth"),
        "wav", "AI Analysis (tempo octave)",
        "140 or 70 BPM (a half-time trap beat: either is right, the other shows as the "
        "alternative), F minor (4A)")

    bpm = 100
    backing = track("acoustic", bpm, 7, "major", 48, lead=False)
    # G major melody, one syllable per note; -1 = rest. Two 8-bar phrases (~19 s each).
    phrase = [(67, 1, "a"), (71, 1, "o"), (74, 2, "e"), (72, 1, "a"), (71, 1, "i"),
              (69, 2, "o"), (-1, 1, ""), (67, 1, "a"), (69, 1, "e"), (71, 1, "a"),
              (72, 2, "o"), (71, 1, "i"), (69, 1, "a"), (67, 3, "o"), (-1, 1, ""),
              (74, 1, "a"), (76, 1, "e"), (74, 2, "o"), (72, 1, "a"), (71, 1, "i"),
              (72, 2, "e"), (-1, 1, ""), (71, 1, "a"), (69, 1, "o"), (67, 4, "a")]
    voice = singer(phrase * 2, bpm)
    lead_in = int(4 * 240 / bpm * SR)  # vocal enters after 4 bars
    song = backing.copy()
    end = min(len(song), lead_in + len(voice))
    song[lead_in:end] += np.stack([voice[: end - lead_in]] * 2, 1) * 0.9
    add("05_song-with-vocal_100bpm_G-major", song, "wav",
        "Style Transfer · Remix · Cover Studio (upload) · vocals detected",
        "100 BPM, G major (9B); a centred synthetic singer from 0:09.6 over a stereo acoustic "
        "backing. Remix keeps the voice and swaps the beat. The singer is synthetic, so the "
        "tagger may not call it vocals and voice conversion sounds rough: use a real song "
        "to judge quality")
    add("06_acapella_100bpm_G-major", np.stack([voice] * 2, 1), "wav",
        "Remix / Cover vocal-only check",
        "The same singer alone: separation should leave almost nothing in the music stem")

    add("07_hum-melody_96bpm_A-minor", hum(), "wav", "Voice-to-Beat (melody)",
        "A hummed original melody in A minor at ~96 BPM: notes should transcribe in key and "
        "the beat should be built around it")
    add("08_beatbox-groove_92bpm", beatbox(), "wav", "Voice-to-Beat (beatbox)",
        "Kick / hat / snare pattern at 92 BPM: the groove replaces the genre's drums")

    lines = [
        "# AutoMixAI test pack", "",
        "Original audio generated by `infra/samples/make_test_pack.py` from the app's own "
        "synthesisers. Royalty-free, no copyrighted material. Every track is mastered to "
        "-14 LUFS.", "",
        "| File | Test with | Expected result |", "| --- | --- | --- |",
        *[f"| `{f}` | {feat} | {exp} |" for f, feat, exp in rows],
        "", "## Features that need real recordings", "",
        "- **My Voice**: record yourself (the consent phrase must be read live, by design).",
        "- **Shazam AI**: play a real, released song from another device near the mic; "
        "synthetic tracks aren't in any catalogue.",
        "- **Cover Studio**: search a real song and use *Full song · auto* or *Quick test · "
        "30 s*; or upload `05` to test the pipeline end to end.",
        "- **AI Lyrics / Beat Gen / Sing My Song**: text prompts only, no files needed.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  README.md")


if __name__ == "__main__":
    main()
