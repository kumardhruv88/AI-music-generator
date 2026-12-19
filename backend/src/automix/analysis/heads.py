"""AutoMix's own trained heads on top of the EfficientAT tagger (infra/kaggle/).

Each head is a tiny linear or one-hidden-layer network, trained on Kaggle on the tagger's
pooled embedding plus log AudioSet probabilities, and shipped as an .npz that runs in numpy:
no extra model runtime, about a millisecond per track.

  genre_head.npz       FMA top-level genres (commercial-licence tracks), softmax
  instrument_head.npz  OpenMIC-2018's 20 instruments incl. voice, sigmoid + per-class thresholds
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# FMA genre -> the lowercase keys the frontend renders (shared with the AudioSet mapping)
FMA_GENRES: dict[str, str] = {
    "Blues": "blues", "Classical": "classical", "Country": "country",
    "Easy Listening": "easy-listening", "Electronic": "edm", "Experimental": "experimental",
    "Folk": "folk", "Hip-Hop": "hiphop", "Instrumental": "instrumental",
    "International": "world", "Jazz": "jazz", "Old-Time / Historic": "old-time",
    "Pop": "pop", "Rock": "rock", "Soul-RnB": "rnb", "Spoken": "spoken",
}

# AudioSet genre keys that are a finer reading of a broad FMA genre: when the zero-shot
# mapping's top pick refines the head's answer, the finer label is kept.
REFINES: dict[str, frozenset[str]] = {
    "rock": frozenset({"metal"}),
    "edm": frozenset({"dnb", "ambient", "disco"}),
    "rnb": frozenset({"funk", "gospel", "disco"}),
    "world": frozenset({"latin", "reggae", "afrobeats", "bollywood", "carnatic",
                        "middle-eastern", "ska"}),
    "country": frozenset({"folk"}),
    "instrumental": frozenset({"ambient", "classical"}),
}

OPENMIC_INSTRUMENTS: dict[str, str] = {
    "accordion": "Accordion", "banjo": "Banjo", "bass": "Bass", "cello": "Cello",
    "clarinet": "Clarinet", "cymbals": "Cymbals", "drums": "Drums", "flute": "Flute",
    "guitar": "Guitar", "mallet_percussion": "Mallet Percussion", "mandolin": "Mandolin",
    "organ": "Organ", "piano": "Piano", "saxophone": "Saxophone", "synthesizer": "Synthesizer",
    "trombone": "Trombone", "trumpet": "Trumpet", "ukulele": "Ukulele", "violin": "Violin",
    "voice": "Voice",
}


@dataclass(frozen=True)
class Head:
    classes: list[str]
    kind: str  # "softmax" | "sigmoid"
    tagger: str
    mean: np.ndarray
    std: np.ndarray
    layers: list[tuple[np.ndarray, np.ndarray]]
    eps: float
    thresholds: np.ndarray | None

    @classmethod
    def load(cls, path: Path) -> Head:
        with np.load(path, allow_pickle=False) as d:
            layers = []
            while f"W{len(layers)}" in d.files:
                i = len(layers)
                layers.append((d[f"W{i}"].astype(np.float32), d[f"b{i}"].astype(np.float32)))
            if not layers:
                raise ValueError(f"{path.name} has no layers")
            return cls(
                classes=[str(c) for c in d["classes"]], kind=str(d["kind"]),
                tagger=str(d["tagger"]), mean=d["mean"].astype(np.float32),
                std=d["std"].astype(np.float32), layers=layers, eps=float(d["eps"]),
                thresholds=d["thresholds"].astype(np.float32) if "thresholds" in d.files
                else None,
            )

    @property
    def dim(self) -> int:
        return len(self.mean)

    def __call__(self, probs: np.ndarray, embedding: np.ndarray) -> np.ndarray:
        """Class probabilities from the tagger's mean probabilities and pooled embedding."""
        x = np.concatenate([np.asarray(embedding, np.float32),
                            np.log(np.asarray(probs, np.float32) + self.eps)])
        if x.shape[0] != self.dim:
            raise ValueError(f"head expects {self.dim} features, got {x.shape[0]}")
        h = (x - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        if self.kind == "softmax":
            e = np.exp(h - h.max())
            return (e / e.sum()).astype(np.float32)
        return (1.0 / (1.0 + np.exp(-h))).astype(np.float32)


@dataclass(frozen=True)
class Heads:
    genre: Head | None = None
    instruments: Head | None = None

    @classmethod
    def load(cls, models_dir: Path, tagger: str) -> Heads:
        """The heads trained for this tagger model; missing or mismatched files are skipped."""
        found = {}
        for name, file in (("genre", "genre_head.npz"), ("instruments", "instrument_head.npz")):
            path = Path(models_dir) / file
            if path.exists():
                head = Head.load(path)
                if head.tagger == tagger:
                    found[name] = head
        return cls(**found)

    def __bool__(self) -> bool:
        return self.genre is not None or self.instruments is not None
