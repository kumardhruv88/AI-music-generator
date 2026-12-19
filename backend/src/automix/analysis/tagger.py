"""Genre, mood, instrument and vocal tagging with an EfficientAT AudioSet model (ONNX).

The model (MobileNetV3 trained on AudioSet's 527 classes) runs on CPU through onnxruntime,
so tagging is permanent and free: no GPU, no hosted API, no quota. The mel front end is
re-implemented in numpy to match EfficientAT's torch preprocessing exactly; the export
workflow ships a reference waveform with torch's mel and probabilities to prove it.

AudioSet's music classes are mapped onto the genre / mood / instrument keys the frontend
already renders.
"""

from __future__ import annotations

import csv
import threading
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from automix.analysis.heads import FMA_GENRES, OPENMIC_INSTRUMENTS, REFINES, Heads

MODELS_DIR = Path(__file__).parent / "models"

SR = 32000
N_FFT = 1024
WIN = 800
HOP = 320
WINDOW_S = 10.0  # the models were trained on 10 s clips
MAX_WINDOWS = 3

# genre key -> AudioSet display names; a genre scores the max over its classes
GENRES: dict[str, tuple[str, ...]] = {
    "pop": ("Pop music",),
    "hiphop": ("Hip hop music",),
    "rock": ("Rock music", "Punk rock", "Grunge", "Progressive rock", "Rock and roll",
             "Psychedelic rock"),
    "metal": ("Heavy metal",),
    "rnb": ("Rhythm and blues", "Soul music"),
    "reggae": ("Reggae",),
    "country": ("Country", "Bluegrass"),
    "funk": ("Funk",),
    "folk": ("Folk music",),
    "jazz": ("Jazz", "Swing music"),
    "disco": ("Disco",),
    "classical": ("Classical music", "Opera"),
    "edm": ("Electronic music", "House music", "Techno", "Electronica",
            "Electronic dance music", "Trance music", "Dubstep"),
    "dnb": ("Drum and bass",),
    "ambient": ("Ambient music", "New-age music"),
    "latin": ("Music of Latin America", "Salsa music", "Flamenco"),
    "blues": ("Blues",),
    "afrobeats": ("Afrobeat", "Music of Africa"),
    "gospel": ("Gospel music", "Christian music"),
    "ska": ("Ska",),
    "bollywood": ("Music of Bollywood",),
    "carnatic": ("Carnatic music",),
    "middle-eastern": ("Middle Eastern music",),
}

MOODS: dict[str, str] = {
    "Happy music": "happy",
    "Funny music": "happy",
    "Sad music": "sad",
    "Tender music": "romantic",
    "Exciting music": "energetic",
    "Angry music": "angry",
    "Scary music": "dark",
}

INSTRUMENTS: dict[str, str] = {
    "Guitar": "Guitar",
    "Acoustic guitar": "Acoustic Guitar",
    "Electric guitar": "Electric Guitar",
    "Bass guitar": "Bass Guitar",
    "Piano": "Piano",
    "Electric piano": "Electric Piano",
    "Organ": "Organ",
    "Synthesizer": "Synthesizer",
    "Drum machine": "Drum Machine",
    "Drum kit": "Drums",
    "Tabla": "Tabla",
    "Sitar": "Sitar",
    "Violin, fiddle": "Violin",
    "Cello": "Cello",
    "String section": "Strings",
    "Orchestra": "Orchestra",
    "Trumpet": "Trumpet",
    "Brass instrument": "Brass",
    "Saxophone": "Saxophone",
    "Flute": "Flute",
    "Harp": "Harp",
    "Accordion": "Accordion",
    "Harmonica": "Harmonica",
    "Banjo": "Banjo",
    "Ukulele": "Ukulele",
    "Mandolin": "Mandolin",
    "Marimba, xylophone": "Marimba",
    "Scratching (performance technique)": "Turntables",
}

VOCALS = ("Singing", "Male singing", "Female singing", "Child singing", "Synthetic singing",
          "Rapping", "Choir", "Vocal music", "A capella")

# classes that describe "this is music" rather than anything useful as a tag
_NOT_TAGS = {"Music", "Musical instrument", "Song", "Speech"}
_MUSIC_RANGE = range(137, 283)  # AudioSet's music subtree (instruments, genres, moods)
_TAG_RANGE = (*range(27, 38), *_MUSIC_RANGE)  # singing classes + music subtree

# AudioSet probabilities averaged over a whole track run low; these were calibrated on
# real songs (rap/reggae/pop vocals score 0.03-0.3, instrumental jazz/EDM below 0.01).
VOCAL_THRESHOLD = 0.03
MOOD_THRESHOLD = 0.08
INSTRUMENT_THRESHOLD = 0.02

# AudioSet instrument names the OpenMIC head also covers; anything else (sitar, tabla, harp,
# harmonica, turntables...) is still reported from AudioSet when the head finds nothing.
_HEAD_COVERED = {None, "Guitar", "Acoustic Guitar", "Electric Guitar", "Bass Guitar", "Piano",
                 "Electric Piano", "Organ", "Synthesizer", "Drum Machine", "Drums", "Violin",
                 "Cello", "Trumpet", "Saxophone", "Flute", "Accordion", "Banjo", "Ukulele",
                 "Mandolin", "Marimba", "Brass", "Strings"}


def hann_symmetric(n: int) -> np.ndarray:
    """torch.hann_window(n, periodic=False)."""
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))).astype(np.float32)


def log_mel(wave: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """EfficientAT's AugmentMelSTFT in eval mode, in numpy. wave: mono float32 at 32 kHz.

    pre-emphasis -> centred, reflect-padded STFT (800-sample symmetric Hann zero-padded to
    1024, hop 320) -> power -> Kaldi mel (128) -> log(x + 1e-5) -> (x + 4.5) / 5
    """
    x = np.asarray(wave, dtype=np.float32)
    x = x[1:] - 0.97 * x[:-1]
    pad = N_FFT // 2
    if len(x) <= pad:  # reflect padding needs more samples than the pad width
        x = np.pad(x, (0, pad + 1 - len(x)))
    x = np.pad(x, (pad, pad), mode="reflect")
    window = np.zeros(N_FFT, dtype=np.float32)
    left = (N_FFT - WIN) // 2
    window[left:left + WIN] = hann_symmetric(WIN)
    n_frames = 1 + (len(x) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, N_FFT), strides=(x.strides[0] * HOP, x.strides[0]))
    spec = np.fft.rfft(frames * window, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32).T  # [513, frames]
    mel = basis @ power
    return ((np.log(mel + 1e-5) + 4.5) / 5.0).astype(np.float32)


def windows(wave: np.ndarray, sr: int = SR, seconds: float = WINDOW_S,
            limit: int = MAX_WINDOWS) -> list[np.ndarray]:
    """Up to `limit` evenly spread 10 s windows (the whole clip if it is shorter)."""
    size = int(seconds * sr)
    if len(wave) <= size:
        return [wave]
    count = min(limit, int(np.ceil(len(wave) / size)))
    starts = np.linspace(0, len(wave) - size, count).astype(int)
    return [wave[s:s + size] for s in starts]


@dataclass(frozen=True)
class Tags:
    genre: str
    genre_confidence: float
    genre_top3: list[dict[str, Any]]
    mood: str
    mood_confidence: float
    has_vocals: bool
    vocal_confidence: float
    dominant_instrument: str | None
    instrument_confidence: float
    instruments_top3: list[dict[str, Any]]
    tags: list[str]
    tag_scores: list[dict[str, Any]]
    tagger: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _r(x: float) -> float:
    return round(float(x), 4)


class AudioTagger:
    """Loads lazily (first use) and is safe to share between request threads."""

    def __init__(self, model: str = "mn10_as", models_dir: Path = MODELS_DIR,
                 use_heads: bool = True):
        self.model = model
        self.dir = Path(models_dir)
        self.use_heads = use_heads
        self._lock = threading.Lock()
        self._session = None

    @cached_property
    def heads(self) -> Heads:
        """Our Kaggle-trained heads for this model (empty when none ship or they're disabled)."""
        return Heads.load(self.dir, self.model) if self.use_heads else Heads()

    @property
    def version(self) -> str:
        """Identifies what produced the tags, for the analysis cache."""
        return f"{self.model}+heads-1" if self.heads else self.model

    @property
    def model_path(self) -> Path:
        return self.dir / f"efficientat_{self.model}.onnx"

    @property
    def available(self) -> bool:
        return self.model_path.exists() and (self.dir / "efficientat_mel_basis.npy").exists()

    @cached_property
    def labels(self) -> list[str]:
        with open(self.dir / "audioset_labels.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return [r["display_name"] for r in sorted(rows, key=lambda r: int(r["index"]))]

    @cached_property
    def index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.labels)}

    @cached_property
    def basis(self) -> np.ndarray:
        return np.load(self.dir / "efficientat_mel_basis.npy").astype(np.float32)

    def session(self):
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2  # free hosts have very few cores
                opts.inter_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(self.model_path), opts, providers=["CPUExecutionProvider"])
            return self._session

    def predict(self, mel: np.ndarray) -> np.ndarray:
        """mel [128, frames] -> probabilities [527]."""
        out = self.session().run(None, {"mel": mel[None, None]})[0]
        return np.asarray(out[0], dtype=np.float32)

    def probabilities(self, wave: np.ndarray) -> np.ndarray:
        """Mean class probabilities over up to three 10 s windows of a 32 kHz mono signal."""
        probs = [self.predict(log_mel(w, self.basis)) for w in windows(wave)]
        return np.mean(probs, axis=0)

    def features(self, wave: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """(mean probabilities [527], mean embedding [D] or None for an older export) over the
        same windows as probabilities(): the inputs our trained heads read."""
        probs, embs = [], []
        for w in windows(wave):
            outs = self.session().run(None, {"mel": log_mel(w, self.basis)[None, None]})
            probs.append(np.asarray(outs[0][0], dtype=np.float32))
            if len(outs) > 1:
                embs.append(np.asarray(outs[1][0], dtype=np.float32))
        return np.mean(probs, axis=0), (np.mean(embs, axis=0) if embs else None)

    def tag(self, wave: np.ndarray) -> Tags:
        if not self.heads:
            return self.interpret(self.probabilities(wave))
        probs, embedding = self.features(wave)
        tags = self.interpret(probs)
        return tags if embedding is None else self.refine(tags, probs, embedding)

    def refine(self, tags: Tags, probs: np.ndarray, embedding: np.ndarray) -> Tags:
        """Genre, instruments and vocals from the trained heads; mood and tags stay AudioSet."""
        out = tags
        if self.heads.genre is not None:
            p = self.heads.genre(probs, embedding)
            order = np.argsort(-p)[:3]
            top = [{"genre": FMA_GENRES.get(self.heads.genre.classes[i],
                                            self.heads.genre.classes[i].lower()),
                    "confidence": _r(p[i]), "score": _r(p[i])} for i in order]
            if tags.genre in REFINES.get(top[0]["genre"], ()):  # e.g. rock -> metal
                top[0] = {**top[0], "genre": tags.genre}
                top = [top[0]] + [g for g in top[1:] if g["genre"] != tags.genre]
            out = replace(out, genre=top[0]["genre"], genre_confidence=top[0]["confidence"],
                          genre_top3=top)
        head = self.heads.instruments
        if head is not None:
            q = head(probs, embedding)
            thr = head.thresholds if head.thresholds is not None else np.full(len(q), 0.5)
            names = head.classes
            changes = {}
            if "voice" in names:
                v = names.index("voice")
                changes |= {"has_vocals": bool(q[v] >= thr[v]), "vocal_confidence": _r(q[v])}
            ranked = sorted((i for i, n in enumerate(names) if n != "voice"),
                            key=lambda i: -q[i])
            top_inst = [{"instrument": OPENMIC_INSTRUMENTS.get(names[i], names[i].title()),
                         "confidence": _r(q[i])} for i in ranked[:3]]
            lead = ranked[0]
            if q[lead] >= thr[lead]:
                changes |= {"dominant_instrument": top_inst[0]["instrument"],
                            "instrument_confidence": top_inst[0]["confidence"],
                            "instruments_top3": top_inst}
            elif tags.dominant_instrument in _HEAD_COVERED:
                # otherwise nothing OpenMIC knows is playing: keep AudioSet's find (sitar...)
                changes |= {"dominant_instrument": None,
                            "instrument_confidence": top_inst[0]["confidence"],
                            "instruments_top3": top_inst}
            out = replace(out, **changes)
        return replace(out, tagger=f"efficientat-{self.model}+automix-heads")

    def interpret(self, probs: np.ndarray) -> Tags:
        p = {name: float(probs[i]) for name, i in self.index.items()}

        genres = sorted(((g, max(p.get(c, 0.0) for c in classes))
                         for g, classes in GENRES.items()), key=lambda kv: -kv[1])
        total = sum(s for _, s in genres[:3]) or 1.0
        genre_top3 = [{"genre": g, "confidence": _r(s / total), "score": _r(s)}
                      for g, s in genres[:3]]

        mood_scores: dict[str, float] = {}
        for cls, mood in MOODS.items():
            mood_scores[mood] = max(mood_scores.get(mood, 0.0), p.get(cls, 0.0))
        mood, mood_conf = max(mood_scores.items(), key=lambda kv: kv[1])
        if mood_conf < MOOD_THRESHOLD:
            mood = "neutral"

        vocal = max(p.get(c, 0.0) for c in VOCALS)

        instruments = sorted(((name, p.get(cls, 0.0)) for cls, name in INSTRUMENTS.items()),
                             key=lambda kv: -kv[1])
        top_inst = [{"instrument": n, "confidence": _r(s)} for n, s in instruments[:3]]
        lead = top_inst[0]

        tag_ids = sorted((i for i in _TAG_RANGE if self.labels[i] not in _NOT_TAGS),
                         key=lambda i: -probs[i])[:8]
        tag_scores = [{"tag": self.labels[i], "score": _r(probs[i])}
                      for i in tag_ids if probs[i] >= 0.05]

        return Tags(
            genre=genres[0][0],
            genre_confidence=genre_top3[0]["confidence"],
            genre_top3=genre_top3,
            mood=mood,
            mood_confidence=_r(mood_conf),
            has_vocals=vocal >= VOCAL_THRESHOLD,
            vocal_confidence=_r(vocal),
            dominant_instrument=lead["instrument"] if lead["confidence"] >= INSTRUMENT_THRESHOLD
            else None,
            instrument_confidence=top_inst[0]["confidence"],
            instruments_top3=top_inst,
            tags=[t["tag"] for t in tag_scores],
            tag_scores=tag_scores,
            tagger=f"efficientat-{self.model}",
        )
