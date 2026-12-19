"""Kaggle kernel 2/2: train AutoMix's own genre and instrument heads on tagger features.

Input: the output of kernel 1 (automix-tagger-features): the production tagger's pooled
embedding [960] and AudioSet probabilities [527] per clip.

Heads (tiny, shipped as .npz and run in numpy on the API server):
  genre       FMA top-level genre, softmax. Commercial-licence FMA tracks only.
  instruments OpenMIC-2018's 20 instruments (incl. voice), multi-label sigmoid with a masked
              loss (OpenMIC only annotates some labels per clip) and per-class thresholds.

Model selection: linear vs one-hidden-layer MLP, x weight decay, chosen on validation data
(FMA's artist-filtered validation split; a track-grouped 15% of OpenMIC train). Reported on
the untouched test splits, next to the zero-shot AudioSet mapping the API used before.

Outputs in /kaggle/working: genre_head.npz, instrument_head.npz, metrics.json, report.md
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

torch.manual_seed(0)
rng = np.random.default_rng(0)
# Paths can be overridden to dry-run the script off Kaggle on synthetic features.
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)
INPUT_ROOT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))


def find_input(*names: str) -> Path:
    """First match, in order of preference, anywhere under the input root (each upstream kernel
    is mounted in its own folder)."""
    for name in names:
        hit = next(INPUT_ROOT.rglob(name), None)
        if hit is not None:
            return hit
    raise SystemExit(f"none of {names} under {INPUT_ROOT}")


# Genre: every FMA-medium track when that run exists (testing build), else commercial only
GENRE_FILE = find_input("fma_all_features.npz", "fma_features.npz")
OPENMIC_FILE = find_input("openmic_features.npz")
print("genre features:", GENRE_FILE, "| instrument features:", OPENMIC_FILE, flush=True)
EPS = 1e-4
MIN_TRAIN = int(os.environ.get("MIN_TRAIN", "50"))


def audioset_labels() -> list[str]:
    """AudioSet display names, in output order, from the repo's labels CSV."""
    path = os.environ.get("LABELS_CSV")
    if not path:
        repo = Path("/kaggle/temp/repo")
        if not repo.exists():
            subprocess.run(["git", "clone", "--depth", "1",
                            "https://github.com/kumardhruv88/AI-music-generator", str(repo)],
                           check=True)
        path = repo / "backend/src/automix/analysis/models/audioset_labels.csv"
    with open(path, encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["index"]))
    return [r["display_name"] for r in rows]


LABELS = audioset_labels()


def label_index(*names: str) -> list[int]:
    """AudioSet indices whose display name (or any comma-separated alias) matches."""
    want = {n.lower() for n in names}
    out = []
    for i, name in enumerate(LABELS):
        aliases = {a.strip().lower() for a in name.split(",")} | {name.lower()}
        if aliases & want:
            out.append(i)
    return out


def features(d) -> np.ndarray:
    emb = d["emb"].astype(np.float32)
    probs = d["probs"].astype(np.float32)
    return np.concatenate([emb, np.log(probs + EPS)], axis=1)


class Head(torch.nn.Module):
    def __init__(self, dim: int, out: int, hidden: int):
        super().__init__()
        layers: list[torch.nn.Module] = []
        if hidden:
            layers += [torch.nn.Dropout(0.2), torch.nn.Linear(dim, hidden), torch.nn.ReLU(),
                       torch.nn.Dropout(0.3)]
            dim = hidden
        layers.append(torch.nn.Linear(dim, out))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def export(self) -> dict[str, np.ndarray]:
        linears = [m for m in self.net if isinstance(m, torch.nn.Linear)]
        out = {}
        for i, m in enumerate(linears):
            out[f"W{i}"] = m.weight.detach().numpy().T.astype(np.float32)
            out[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
        return out


def fit(x, y, mask, xv, score_fn, *, out, kind, hidden, wd, class_weight=None, epochs=80):
    model = Head(x.shape[1], out, hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    X, Y = torch.from_numpy(x), torch.from_numpy(y)
    M = torch.from_numpy(mask) if mask is not None else None
    cw = torch.from_numpy(class_weight) if class_weight is not None else None
    best, best_state, stale = -1.0, None, 0
    n = len(X)
    for _epoch in range(epochs):
        model.train()
        for idx in torch.randperm(n).split(256):
            logits = model(X[idx])
            if kind == "softmax":
                loss = torch.nn.functional.cross_entropy(logits, Y[idx].long(), weight=cw)
            else:
                raw = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, Y[idx], reduction="none")
                loss = (raw * M[idx]).sum() / M[idx].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = score_fn(model(torch.from_numpy(xv)).numpy())
        if score > best + 1e-4:
            best, stale = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def search(name, train, val, score_fn, **kw):
    results, best_score = [], -np.inf
    for hidden in (0, 256):
        for wd in (1e-4, 1e-3, 1e-2, 5e-2):
            t0 = time.time()
            model, score = fit(*train, val, score_fn, hidden=hidden, wd=wd, **kw)
            results.append({"hidden": hidden, "weight_decay": wd, "val": round(score, 4),
                            "seconds": round(time.time() - t0, 1)})
            print(name, results[-1], flush=True)
            if score > best_score:
                best_score, best_model, best_cfg = score, model, results[-1]
    return best_model, best_cfg, results


def predict(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()


metrics: dict = {}
report = ["# AutoMix trained heads", ""]

# ── genre (FMA, commercial licences) ───────────────────────────────────────────────────────
d = np.load(GENRE_FILE, allow_pickle=True)
X, genre, split = features(d), d["genre"].astype(str), d["split"].astype(str)
counts = {g: int(((genre == g) & (split == "training")).sum()) for g in np.unique(genre)}
classes = sorted(g for g, c in counts.items() if c >= MIN_TRAIN)
keep = np.isin(genre, classes)
X, genre, split = X[keep], genre[keep], split[keep]
y = np.array([classes.index(g) for g in genre], dtype=np.int64)
tr, va, te = split == "training", split == "validation", split == "test"
mean, std = X[tr].mean(0), X[tr].std(0) + 1e-6
Z = ((X - mean) / std).astype(np.float32)
freq = np.bincount(y[tr], minlength=len(classes)).astype(np.float32)
cw = (freq.sum() / (len(classes) * freq)) ** 0.5  # soften the imbalance, don't invert it fully


def genre_score(logits):
    return f1_score(y[va], logits.argmax(1), average="macro")


model, cfg, grid = search("genre", (Z[tr], y[tr], None), Z[va], genre_score, out=len(classes),
                          kind="softmax", class_weight=cw.astype(np.float32))
pred = predict(model, Z[te]).argmax(1)
gm = {
    "classes": classes, "train_counts": {c: counts[c] for c in classes},
    "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
    "chosen": cfg, "grid": grid,
    "test_accuracy": round(accuracy_score(y[te], pred), 4),
    "test_macro_f1": round(f1_score(y[te], pred, average="macro"), 4),
    "test_balanced_accuracy": round(balanced_accuracy_score(y[te], pred), 4),
    "per_class_f1": dict(zip(classes, np.round(f1_score(y[te], pred, average=None), 4).tolist())),
    "confusion": confusion_matrix(y[te], pred).tolist(),
}

# Baseline: the API's previous zero-shot rule (highest mapped AudioSet class) on the same clips.
AUDIOSET_GENRES = {
    "Rock": ("Rock music", "Heavy metal", "Punk rock", "Grunge", "Progressive rock",
             "Rock and roll", "Psychedelic rock"),
    "Electronic": ("Electronic music", "Techno", "House music", "Dubstep", "Drum and bass",
                   "Electronica", "Electronic dance music", "Trance music", "Ambient music"),
    "Hip-Hop": ("Hip hop music",), "Folk": ("Folk music",), "Pop": ("Pop music",),
    "Classical": ("Classical music", "Opera"), "Jazz": ("Jazz",),
    "Country": ("Country", "Bluegrass"), "Soul-RnB": ("Rhythm and blues", "Soul music", "Funk"),
    "Blues": ("Blues",), "Spoken": ("Speech",),
    "International": ("Music of Latin America", "Music of Africa", "Music of Asia",
                      "Middle Eastern music", "Reggae", "Salsa music", "Flamenco"),
}
mapped = [c for c in classes if c in AUDIOSET_GENRES and label_index(*AUDIOSET_GENRES[c])]
probs_te = d["probs"][keep][te].astype(np.float32)
scores = np.stack([probs_te[:, label_index(*AUDIOSET_GENRES[c])].max(1) for c in mapped], 1)
sub = np.isin(np.array(classes)[y[te]], mapped)
base_pred = np.array(mapped)[scores.argmax(1)]
truth = np.array(classes)[y[te]]
gm["baseline_audioset"] = {
    "classes": mapped, "n": int(sub.sum()),
    "accuracy": round(float((base_pred[sub] == truth[sub]).mean()), 4),
    "macro_f1": round(f1_score(truth[sub], base_pred[sub], labels=mapped, average="macro"), 4),
    "head_accuracy_same_clips": round(float((np.array(classes)[pred][sub] == truth[sub]).mean()),
                                      4),
    "head_macro_f1_same_clips": round(
        f1_score(truth[sub], np.array(classes)[pred][sub], labels=mapped, average="macro"), 4),
}
# Fairer head-vs-AudioSet check: the head restricted to the same mapped classes as the baseline
logits_te = predict(model, Z[te])
mapped_idx = [classes.index(c) for c in mapped]
restricted = np.array(mapped)[np.asarray(logits_te)[:, mapped_idx].argmax(1)]
gm["baseline_audioset"]["head_accuracy_same_clips_same_classes"] = round(
    float((restricted[sub] == truth[sub]).mean()), 4)
gm["source"] = GENRE_FILE.name
metrics["genre"] = gm
np.savez_compressed(WORK / "genre_head.npz", mean=mean.astype(np.float32),
                    std=std.astype(np.float32), classes=np.array(classes), kind="softmax",
                    tagger="mn10_as", features="embedding+log(probs+1e-4)", eps=EPS,
                    **model.export())

# ── instruments (OpenMIC-2018) ─────────────────────────────────────────────────────────────
d = np.load(OPENMIC_FILE, allow_pickle=True)
X = features(d)
inst = [str(c) for c in d["classes"]]
y_true, y_mask = d["y_true"].astype(np.float32), d["y_mask"].astype(bool)
Y = (y_true >= 0.5).astype(np.float32)
M = y_mask.astype(np.float32)
split = d["split"].astype(str)
tracks = np.array([str(k).split("_")[0] for k in d["sample_key"]])
train_tracks = np.unique(tracks[split == "train"])
val_tracks = set(rng.choice(train_tracks, size=int(0.15 * len(train_tracks)), replace=False))
va = (split == "train") & np.isin(tracks, list(val_tracks))
tr = (split == "train") & ~va
te = split == "test"
mean, std = X[tr].mean(0), X[tr].std(0) + 1e-6
Z = ((X - mean) / std).astype(np.float32)


def masked_ap(scores, rows):
    aps = []
    for k in range(len(inst)):
        m = y_mask[rows, k]
        if m.sum() and 0 < Y[rows, k][m].sum() < m.sum():
            aps.append(average_precision_score(Y[rows, k][m], scores[:, k][m]))
        else:
            aps.append(np.nan)
    return np.array(aps)


def inst_score(logits):
    return float(np.nanmean(masked_ap(logits, va)))


model, cfg, grid = search("instruments", (Z[tr], Y[tr], M[tr]), Z[va], inst_score,
                          out=len(inst), kind="sigmoid")
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
p_va, p_te = sig(predict(model, Z[va])), sig(predict(model, Z[te]))


def tune(scores_va):
    """Per-class threshold that maximises F1 on validation."""
    out = []
    for k in range(len(inst)):
        m = y_mask[va, k]
        best_t, best_f = 0.5, -1
        for t in np.linspace(0.05, 0.95, 37):
            f = f1_score(Y[va, k][m], scores_va[m, k] >= t, zero_division=0)
            if f > best_f:
                best_t, best_f = t, f
        out.append(best_t)
    return np.array(out, dtype=np.float32)


def f1s(scores_te, thresholds):
    return np.array([f1_score(Y[te, k][y_mask[te, k]], scores_te[y_mask[te, k], k]
                              >= thresholds[k], zero_division=0) for k in range(len(inst))])


thr = tune(p_va)
ap_head, f1_head = masked_ap(p_te, te), f1s(p_te, thr)

AUDIOSET_INSTRUMENTS = {
    "accordion": ("Accordion",), "banjo": ("Banjo",), "bass": ("Bass guitar", "Double bass"),
    "cello": ("Cello",), "clarinet": ("Clarinet",),
    "cymbals": ("Cymbal", "Crash cymbal", "Hi-hat"),
    "drums": ("Drum kit", "Drum", "Snare drum", "Bass drum"), "flute": ("Flute",),
    "guitar": ("Guitar", "Acoustic guitar", "Electric guitar"),
    "mallet_percussion": ("Marimba", "Xylophone", "Vibraphone", "Glockenspiel"),
    "mandolin": ("Mandolin",), "organ": ("Organ", "Hammond organ", "Electronic organ"),
    "piano": ("Piano", "Electric piano"), "saxophone": ("Saxophone",),
    "synthesizer": ("Synthesizer",), "trombone": ("Trombone",), "trumpet": ("Trumpet",),
    "ukulele": ("Ukulele",), "violin": ("Violin", "Fiddle"),
    "voice": ("Singing", "Male singing", "Female singing", "Choir", "Vocal music", "Rapping"),
}
probs = d["probs"].astype(np.float32)
base = np.stack([probs[:, label_index(*AUDIOSET_INSTRUMENTS.get(c, ("__none__",)))].max(1)
                 if label_index(*AUDIOSET_INSTRUMENTS.get(c, ("__none__",))) else
                 np.zeros(len(probs)) for c in inst], 1)
base_thr = tune(base[va])
ap_base, f1_base = masked_ap(base[te], te), f1s(base[te], base_thr)
metrics["instruments"] = {
    "classes": inst, "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
    "chosen": cfg, "grid": grid,
    "test_map": round(float(np.nanmean(ap_head)), 4),
    "test_macro_f1": round(float(f1_head.mean()), 4),
    "baseline_audioset_map": round(float(np.nanmean(ap_base)), 4),
    "baseline_audioset_macro_f1": round(float(f1_base.mean()), 4),
    "per_class": {c: {"ap": round(float(a), 4), "f1": round(float(f), 4),
                      "threshold": round(float(t), 3), "baseline_ap": round(float(b), 4)}
                  for c, a, f, t, b in zip(inst, ap_head, f1_head, thr, ap_base)},
}
np.savez_compressed(WORK / "instrument_head.npz", mean=mean.astype(np.float32),
                    std=std.astype(np.float32), classes=np.array(inst), thresholds=thr,
                    kind="sigmoid", tagger="mn10_as", features="embedding+log(probs+1e-4)",
                    eps=EPS, **model.export())

# ── report ─────────────────────────────────────────────────────────────────────────────────
g, i = metrics["genre"], metrics["instruments"]
b = g["baseline_audioset"]
report += [
    ("## Genre (FMA, every licence)" if "all" in g["source"] else "## Genre (FMA, commercial-licence tracks)"), "",
    f"Train / val / test clips: {g['n']['train']} / {g['n']['val']} / {g['n']['test']}; "
    f"{len(g['classes'])} classes. Chosen: hidden={g['chosen']['hidden']}, "
    f"weight decay={g['chosen']['weight_decay']}.", "",
    "| | Accuracy | Macro F1 |", "|---|---|---|",
    f"| Trained head (all test clips) | {g['test_accuracy']:.3f} | {g['test_macro_f1']:.3f} |",
    f"| Trained head ({b['n']} clips with an AudioSet equivalent) | "
    f"{b['head_accuracy_same_clips']:.3f} | {b['head_macro_f1_same_clips']:.3f} |",
    f"| Trained head, same clips and same classes as AudioSet | "
    f"{b['head_accuracy_same_clips_same_classes']:.3f} | |",
    f"| Previous AudioSet mapping (same clips) | {b['accuracy']:.3f} | {b['macro_f1']:.3f} |",
    "", f"Genre features: `{g['source']}`.", "", "## Instruments (OpenMIC-2018)", "",
    f"Train / val / test clips: {i['n']['train']} / {i['n']['val']} / {i['n']['test']}. "
    f"Chosen: hidden={i['chosen']['hidden']}, weight decay={i['chosen']['weight_decay']}.", "",
    "| | mAP | Macro F1 |", "|---|---|---|",
    f"| Trained head | {i['test_map']:.3f} | {i['test_macro_f1']:.3f} |",
    f"| Previous AudioSet mapping | {i['baseline_audioset_map']:.3f} | "
    f"{i['baseline_audioset_macro_f1']:.3f} |", "",
    "| Instrument | AP | F1 | Baseline AP |", "|---|---|---|---|",
    *[f"| {c} | {v['ap']:.3f} | {v['f1']:.3f} | {v['baseline_ap']:.3f} |"
      for c, v in i["per_class"].items()],
]
(WORK / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
json.dump(metrics, open(WORK / "metrics.json", "w"), indent=2)
print("\n".join(report))
