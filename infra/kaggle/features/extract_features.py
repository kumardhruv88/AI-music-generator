"""Kaggle kernel 1/2: tagger features for training our own heads.

Runs the *production* tagger code (automix.analysis.tagger, cloned from the repo) over two
commercially usable datasets, so training sees exactly what the API computes at inference:

- FMA medium (30 s clips), keeping only tracks whose licence allows commercial use
  (Creative Commons without NonCommercial, CC0, public domain). Labels: top-level genre.
  Splits: FMA's own artist-filtered training / validation / test.
- OpenMIC-2018 (10 s clips, CC BY 4.0). Labels: 20 instruments incl. voice, with a mask of
  which labels were annotated. Splits: the official split01 train / test.

Outputs in /kaggle/working:
  fma_features.npz      emb [N, 960] float16, probs [N, 527] float16, track_id, genre, split, licence
  openmic_features.npz  emb, probs, sample_key, y_true [N, 20], y_mask [N, 20], split, classes
  extract_report.json   counts, timing, decode failures
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "https://github.com/kumardhruv88/AI-music-generator"
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
TEMP.mkdir(parents=True, exist_ok=True)
MODEL = "mn10_as"
AHEAD = 16  # decoded clips waiting for the tagger
LIMIT = int(os.environ.get("LIMIT", "0"))  # >0: quick smoke run
# "commercial" (default, what ships) or "all": every FMA-medium track, for testing builds
FMA_LICENCES = os.environ.get("FMA_LICENCES", "commercial")
FMA_OUT = os.environ.get("FMA_OUT", "fma_features.npz")
SKIP_OPENMIC = os.environ.get("SKIP_OPENMIC") == "1"


def sh(*cmd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# ── code and model: the same files the API ships ───────────────────────────────────────────
sh("pip", "install", "-q", "onnxruntime>=1.20", "soundfile")
if not (TEMP / "repo").exists():
    sh("git", "clone", "--depth", "1", REPO, str(TEMP / "repo"))
sys.path.insert(0, str(TEMP / "repo" / "backend" / "src"))

import soundfile as sf  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from automix.analysis.tagger import SR, AudioTagger  # noqa: E402

tagger = AudioTagger(MODEL)
assert tagger.available, "tagger model missing from the clone"
import onnxruntime as ort  # noqa: E402

opts = ort.SessionOptions()
opts.intra_op_num_threads = os.cpu_count() or 4
tagger._session = ort.InferenceSession(str(tagger.model_path), opts,
                                       providers=["CPUExecutionProvider"])


def load(path: Path) -> np.ndarray | None:
    """Decode -> mono -> 32 kHz with resample_poly, as automix.audio.io does."""
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        try:
            import librosa
            x, sr = librosa.load(str(path), sr=None, mono=False)
            x = np.atleast_2d(x).T.astype(np.float32)
        except Exception:
            return None
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x if x.size > SR else None


def featurise(paths: list[Path], tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> emb [N, D], probs [N, 527], ok [N] (decode succeeded)."""
    n = len(paths)
    emb = np.zeros((n, 960), np.float16)
    probs = np.zeros((n, 527), np.float16)
    ok = np.zeros(n, bool)
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:  # decode ahead while the model runs...
        ahead: deque = deque()
        feed = iter(paths)
        for path in islice(feed, AHEAD):
            ahead.append(pool.submit(load, path))
        for i in range(n):
            wave = ahead.popleft().result()
            nxt = next(feed, None)  # ...but only AHEAD clips at a time: pool.map would decode
            if nxt is not None:  # all 25k up front and run out of memory
                ahead.append(pool.submit(load, nxt))
            if wave is not None:
                p, e = tagger.features(wave)
                probs[i], emb[i], ok[i] = p, e, True
            if i % 1000 == 0:
                rate = (i + 1) / (time.time() - t0)
                print(f"[{tag}] {i}/{n}  {rate:.1f} clips/s  failures {i + 1 - ok[:i + 1].sum()}",
                      flush=True)
    return emb, probs, ok


report: dict = {"model": MODEL}


# ── FMA medium, commercial-use licences only ───────────────────────────────────────────────
def find(root: str, name: str) -> Path | None:
    for p in Path(root).rglob(name):
        return p
    return None


def find_dir(root: str, name: str) -> Path | None:
    """Breadth-first, so a dataset of 25k files isn't walked just to find its top folder."""
    level = [Path(root)]
    while level:
        nxt = []
        for d in level:
            for c in sorted(d.iterdir()):
                if c.is_dir():
                    if c.name == name:
                        return c
                    nxt.append(c)
        level = nxt
    return None


print("inputs:", sorted(str(p) for p in Path("/kaggle/input").glob("*/*"))[:20], flush=True)
meta_zip = TEMP / "fma_metadata.zip"
if not (TEMP / "fma_metadata").exists():
    sh("wget", "-q", "-O", str(meta_zip), "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip")
    with zipfile.ZipFile(meta_zip) as z:
        z.extractall(TEMP)
tracks = pd.read_csv(TEMP / "fma_metadata" / "tracks.csv", index_col=0, header=[0, 1])
t = pd.DataFrame({
    "subset": tracks[("set", "subset")], "split": tracks[("set", "split")],
    "genre": tracks[("track", "genre_top")], "licence": tracks[("track", "license")].fillna(""),
})
t = t[t.subset.isin(["small", "medium"]) & t.genre.notna()]
lic = t.licence.str.lower()
commercial = (~lic.str.contains("noncommercial|non-commercial|non commercial|common law")) & (
    lic.str.contains("creative commons|public domain|cc0|cc-by|attribution|free art"))
report["fma_medium_tracks"] = int(len(t))
report["fma_licence_counts"] = t.licence.value_counts().head(25).to_dict()
if FMA_LICENCES == "commercial":
    t = t[commercial]
report["fma_licences"] = FMA_LICENCES
report["fma_selected_tracks"] = int(len(t))
audio_dir = find_dir("/kaggle/input", "fma_medium")
while audio_dir and (audio_dir / "fma_medium").exists():
    audio_dir = audio_dir / "fma_medium"
if audio_dir is None:
    raise SystemExit("fma_medium folder not found under /kaggle/input")
paths = [audio_dir / f"{tid:06d}"[:3] / f"{tid:06d}.mp3" for tid in t.index]
exists = np.array([p.exists() for p in paths])
t, paths = t[exists], [p for p, e in zip(paths, exists) if e]
if LIMIT:
    t, paths = t.iloc[:LIMIT], paths[:LIMIT]
print(f"FMA clips ({FMA_LICENCES} licences):", len(paths), t.genre.value_counts().to_dict(),
      flush=True)
start = time.time()
emb, probs, ok = featurise(paths, "fma")
report["fma_seconds"] = round(time.time() - start)
report["fma_failures"] = int((~ok).sum())
np.savez_compressed(WORK / FMA_OUT, emb=emb[ok], probs=probs[ok],
                    track_id=t.index.values[ok], genre=t.genre.values[ok].astype(str),
                    split=t.split.values[ok].astype(str), licence=t.licence.values[ok].astype(str))


# ── OpenMIC-2018 ───────────────────────────────────────────────────────────────────────────
if not SKIP_OPENMIC:
    om = TEMP / "openmic-2018"
    if not om.exists():
        tgz = find("/kaggle/input", "openmic-2018*.tgz")
        if tgz is not None:
            with tarfile.open(tgz) as tar:
                tar.extractall(TEMP)
        else:  # already unpacked by Kaggle
            found = find("/kaggle/input", "openmic-2018.npz")
            om = found.parent if found else om
    data = np.load(om / "openmic-2018.npz", allow_pickle=True)
    keys = data["sample_key"]
    classes = json.load(open(om / "class-map.json"))
    classes = [c for c, _ in sorted(classes.items(), key=lambda kv: kv[1])]
    train_keys = set(pd.read_csv(om / "partitions" / "split01_train.csv", header=None)[0])
    split = np.array(["train" if k in train_keys else "test" for k in keys])
    paths = [om / "audio" / k[:3] / f"{k}.ogg" for k in keys]
    sel = np.arange(len(keys))[: LIMIT or None]
    print("OpenMIC clips:", len(sel), flush=True)
    start = time.time()
    emb, probs, ok = featurise([paths[i] for i in sel], "openmic")
    report["openmic_seconds"] = round(time.time() - start)
    report["openmic_failures"] = int((~ok).sum())
    report["openmic_clips"] = int(ok.sum())
    np.savez_compressed(WORK / "openmic_features.npz", emb=emb[ok], probs=probs[ok],
                        sample_key=keys[sel][ok], y_true=data["Y_true"][sel][ok].astype(np.float16),
                        y_mask=data["Y_mask"][sel][ok], split=split[sel][ok],
                        classes=np.array(classes))


json.dump(report, open(WORK / "extract_report.json", "w"), indent=2, default=str)
print(json.dumps(report, indent=2, default=str))
