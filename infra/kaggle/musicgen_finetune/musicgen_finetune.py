"""Kaggle GPU kernel: LoRA fine-tune MusicGen-small into AutoMix's on-device fallback beat model.

Data (all instrumentals, captions in the app's own prompt style):
  - the beat bank (kernel automix-beat-bank): ACE-Step renders of the genre x mood grid, so the
    small model learns from the big one how our prompts should sound;
  - FMA-medium clips from beat-friendly genres that the AudioSet tagger hears no singing or
    speech in (features from automix-genre-features / automix-tagger-features), captioned with
    their FMA sub-genres plus tempo and key from AutoMix's own analyser.
Training: ylacombe/musicgen-dreamboothing (LoRA, fp16, gradient checkpointing) on the T4.
Outputs in /kaggle/working:
  lora-adapter/          the LoRA weights (merge onto facebook/musicgen-small)
  onnx/                  quantised ONNX export for transformers.js (runs in the browser)
  samples/               base vs fine-tuned renders of the same prompts, for listening
  finetune_report.json   data counts, loss curve, timings

SMOKE = True runs 40 clips for 1 epoch end to end (including the export) before the real run.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

# ── Python 3.12: Kaggle's image is 3.13, which the 2024 training stack has no wheels for. ──
# Build a uv-managed 3.12 venv once, then re-run this script inside it.
PY312 = Path("/kaggle/temp/py312")
STACK = ["torch", "torchaudio", "numpy<2.3", "pandas", "scipy", "soundfile", "librosa",
         "transformers==4.44.2", "peft==0.12.0", "accelerate==0.33.0", "datasets[audio]==2.20.0",
         "sentencepiece", "evaluate", "multiprocess", "protobuf"]
if sys.version_info >= (3, 13) and os.environ.get("AUTOMIX_PY312") != "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(PY312)], check=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(PY312 / "bin" / "python"),
                    *STACK], check=True)
    os.environ["AUTOMIX_PY312"] = "1"
    os.execv(str(PY312 / "bin" / "python"), [str(PY312 / "bin" / "python"), __file__])
print("python", sys.version.split()[0], flush=True)

import numpy as np
import pandas as pd

SMOKE = False  # True runs 40 clips for 1 epoch end to end first
MAX_CLIPS = 40 if SMOKE else 3000
PER_GENRE = 10 if SMOKE else 450
EPOCHS = 1 if SMOKE else 3
VOCAL_MAX = 0.12  # AudioSet singing/speech probability above which a clip is dropped
SR = 32000  # MusicGen's EnCodec rate
GENRES = ["Hip-Hop", "Electronic", "Instrumental", "International", "Soul-RnB", "Pop", "Rock",
          "Jazz", "Experimental", "Folk"]
VOCAL_LABELS = ["Speech", "Singing", "Male singing", "Female singing", "Child singing",
                "Choir", "Rapping", "Vocal music", "Male speech, man speaking",
                "Female speech, woman speaking", "Narration, monologue"]
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
DATA = TEMP / "mgdata"
REPO = TEMP / "automix"
TRAINER = TEMP / "musicgen-dreamboothing"
report: dict = {"smoke": SMOKE}
t_start = time.time()


def sh(*cmd: str, cwd: str | None = None) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


# ── code ───────────────────────────────────────────────────────────────────────────────────
TEMP.mkdir(parents=True, exist_ok=True)
if not REPO.exists():
    sh("git", "clone", "--depth", "1", "https://github.com/kumardhruv88/AI-music-generator",
       str(REPO))
if not TRAINER.exists():
    sh("git", "clone", "--depth", "1", "https://github.com/ylacombe/musicgen-dreamboothing",
       str(TRAINER))
sys.path.insert(0, str(REPO / "backend" / "src"))

import librosa  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from automix.analysis.rhythm import SR as ANALYSIS_SR  # noqa: E402
from automix.analysis.rhythm import analyse_rhythm  # noqa: E402
from automix.analysis.tonal import detect_key  # noqa: E402


def load(path: Path, sr: int) -> np.ndarray | None:
    try:
        x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:  # noqa: BLE001 - fall back to librosa's decoders
        try:
            x, file_sr = librosa.load(str(path), sr=None, mono=True)
        except Exception:  # noqa: BLE001
            return None
    if file_sr != sr:
        g = gcd(int(file_sr), sr)
        x = resample_poly(x, sr // g, int(file_sr) // g).astype(np.float32)
    return x if x.size > 2 * sr else None


def find(name: str) -> Path | None:
    return next(Path("/kaggle/input").rglob(name), None)


# ── data: the beat bank ────────────────────────────────────────────────────────────────────
shutil.rmtree(DATA, ignore_errors=True)
(DATA / "train").mkdir(parents=True)
rows: list[dict] = []
manifest = find("manifest.json")
if manifest is not None:
    bank = json.loads(manifest.read_text())["beats"]
    for beat in bank:
        x = load(manifest.parent / "beats" / beat["file"], SR)
        if x is not None:
            name = f"bank_{beat['id']}.wav"
            sf.write(DATA / "train" / name, x, SR)
            rows.append({"file_name": name, "text": beat["caption"], "source": "beatbank"})
report["beat_bank_clips"] = len(rows)
print("beat bank clips:", len(rows), flush=True)

# ── data: instrumental FMA clips ───────────────────────────────────────────────────────────
features = find("fma_all_features.npz") or find("fma_features.npz")
feat = np.load(features, allow_pickle=True)
with open(REPO / "backend" / "src" / "automix" / "analysis" / "models" /
          "audioset_labels.csv") as fh:
    labels = [r[2] for r in csv.reader(fh)][1:]
vocal_idx = [labels.index(v) for v in VOCAL_LABELS if v in labels]
vocal = feat["probs"][:, vocal_idx].astype(np.float32).max(axis=1)
pick = pd.DataFrame({"track_id": feat["track_id"], "genre": feat["genre"].astype(str),
                     "vocal": vocal})
pick = pick[pick.genre.isin(GENRES) & (pick.vocal < VOCAL_MAX)]
pick = (pick.sort_values("vocal").groupby("genre").head(PER_GENRE)
        .sample(frac=1.0, random_state=0).head(MAX_CLIPS))
report["fma_features_file"] = features.name
report["fma_candidates_per_genre"] = pick.genre.value_counts().to_dict()

meta = TEMP / "fma_metadata"
if not meta.exists():
    sh("wget", "-q", "-O", str(TEMP / "meta.zip"),
       "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip")
    sh("unzip", "-q", "-o", str(TEMP / "meta.zip"), "-d", str(TEMP))
tracks = pd.read_csv(meta / "tracks.csv", index_col=0, header=[0, 1])
titles = pd.read_csv(meta / "genres.csv", index_col=0)["title"].to_dict()
audio_dir = next(p for p in Path("/kaggle/input").rglob("fma_medium") if p.is_dir())
while (audio_dir / "fma_medium").exists():
    audio_dir = audio_dir / "fma_medium"


def caption(tid: int, top: str, bpm: float | None, key: str | None) -> str:
    try:
        subs = [titles[g] for g in json.loads(tracks.loc[tid, ("track", "genres_all")])
                if titles.get(g) and titles[g] != top][:3]
    except (KeyError, ValueError, TypeError):
        subs = []
    names = []
    for name in [*(x.lower() for x in subs), top.lower(), "instrumental"]:
        if name not in names and not any(name in n.split() for n in names):
            names.append(name)
    text = ", ".join(names[:-1]) + " " + names[-1]  # "x, y instrumental"
    while bpm and bpm > 180:
        bpm /= 2
    while bpm and bpm < 70:
        bpm *= 2
    if bpm:
        text += f" at {round(bpm)} BPM"
    if key:
        text += f" in {key}"
    return text


def prepare(row) -> dict | None:
    tid = int(row.track_id)
    path = audio_dir / f"{tid:06d}"[:3] / f"{tid:06d}.mp3"
    x = load(path, SR)
    if x is None:
        return None
    mono = resample_poly(x, ANALYSIS_SR // gcd(SR, ANALYSIS_SR), SR // gcd(SR, ANALYSIS_SR))
    try:
        rhythm = analyse_rhythm(mono.astype(np.float32))
        found = detect_key(mono.astype(np.float32))
        bpm, key = rhythm.bpm, (found.name if found else None)
    except Exception:  # noqa: BLE001 - a caption without tempo/key is still useful
        bpm, key = None, None
    name = f"fma_{tid}.wav"
    sf.write(DATA / "train" / name, x, SR)
    return {"file_name": name, "text": caption(tid, row.genre, bpm, key), "source": "fma"}


with ThreadPoolExecutor(4) as pool:
    for i, out in enumerate(pool.map(prepare, pick.itertuples())):
        if out:
            rows.append(out)
        if i % 250 == 0:
            print(f"fma {i}/{len(pick)}", flush=True)
with open(DATA / "train" / "metadata.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=["file_name", "text"])
    writer.writeheader()
    writer.writerows({"file_name": r["file_name"], "text": r["text"]} for r in rows)
report["clips"] = Counter(r["source"] for r in rows)
report["example_captions"] = [r["text"] for r in rows[:: max(1, len(rows) // 12)]][:12]
report["data_minutes"] = round((time.time() - t_start) / 60, 1)
print(json.dumps(report, indent=1, default=str), flush=True)

# ── train (LoRA) ───────────────────────────────────────────────────────────────────────────
sh("uv", "pip", "install", "-q", "--python", sys.executable, "--no-deps", "-e", str(TRAINER))
lora_dir = TEMP / "lora"
t0 = time.time()
sh(sys.executable, str(TRAINER / "dreambooth_musicgen.py"),
   "--use_lora", "--model_name_or_path", "facebook/musicgen-small",
   "--dataset_name", str(DATA), "--train_split_name", "train",
   "--target_audio_column_name", "audio", "--text_column_name", "text",
   "--output_dir", str(lora_dir), "--overwrite_output_dir", "--do_train", "--fp16",
   "--num_train_epochs", str(EPOCHS), "--gradient_accumulation_steps", "8",
   "--gradient_checkpointing", "--per_device_train_batch_size", "2",
   "--learning_rate", "2e-4", "--adam_beta1", "0.9", "--adam_beta2", "0.99",
   "--weight_decay", "0.1", "--guidance_scale", "3.0", "--logging_steps", "5",
   "--max_duration_in_seconds", "30", "--min_duration_in_seconds", "2",
   "--preprocessing_num_workers", "4", "--dataloader_num_workers", "4",
   "--pad_token_id", "2048", "--decoder_start_token_id", "2048", "--seed", "456",
   "--save_strategy", "no", "--report_to", "none", cwd=str(TRAINER))
report["train_minutes"] = round((time.time() - t0) / 60, 1)
state = next(lora_dir.rglob("trainer_state.json"), None)
if state:
    history = json.loads(state.read_text())["log_history"]
    report["loss"] = [round(h["loss"], 4) for h in history if "loss" in h]

# ── merge, listen, export ──────────────────────────────────────────────────────────────────
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoProcessor, MusicgenForConditionalGeneration  # noqa: E402

processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
base = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
tuned = PeftModel.from_pretrained(base, str(lora_dir)).merge_and_unload()
merged = TEMP / "musicgen-automix"
tuned.save_pretrained(merged)
processor.save_pretrained(merged)
shutil.copytree(lora_dir, WORK / "lora-adapter",
                ignore=shutil.ignore_patterns("checkpoint-*", "*.bin", "optimizer*"),
                dirs_exist_ok=True)

prompts = ["chill lo-fi hip hop beat at 80 BPM in C major, mellow Rhodes, vinyl crackle",
           "dark trap beat at 142 BPM in F minor, hard 808 bass, rolling hi-hats",
           "uplifting house groove at 124 BPM in A minor, piano stabs, four-on-the-floor kick",
           "afrobeats at 104 BPM in D major, log drums, shakers, bright guitar"]
(WORK / "samples").mkdir(exist_ok=True)
fresh = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
for tag, model in (("base", fresh), ("tuned", MusicgenForConditionalGeneration
                                     .from_pretrained(merged))):
    model = model.to("cuda").half().eval()
    for i, text in enumerate(prompts):
        inputs = processor(text=[text], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            audio = model.generate(**inputs, max_new_tokens=500, guidance_scale=3.0)
        sf.write(WORK / "samples" / f"{i}_{tag}.wav", audio[0, 0].float().cpu().numpy(),
                 model.config.audio_encoder.sampling_rate)
    del model
    torch.cuda.empty_cache()

try:  # ONNX for transformers.js, with the converter transformers.js itself uses
    tjs = TEMP / "transformers.js"
    if not tjs.exists():
        sh("git", "clone", "--depth", "1", "--branch", "v3.0.0",
           "https://github.com/huggingface/transformers.js", str(tjs))
    sh("uv", "pip", "install", "-q", "--python", sys.executable, "-r",
       str(tjs / "scripts" / "requirements.txt"))
    sh(sys.executable, "-m", "scripts.convert", "--quantize", "--model_id", str(merged),
       "--output_parent_dir", str(TEMP / "onnx_out"), cwd=str(tjs))
    built = next(p for p in (TEMP / "onnx_out").rglob("onnx") if p.is_dir()).parent
    shutil.copytree(built, WORK / "onnx", dirs_exist_ok=True)
    report["onnx"] = sorted(str(p.relative_to(WORK / "onnx")) for p in (WORK / "onnx").rglob("*")
                            if p.is_file())
except Exception as exc:  # noqa: BLE001 - keep the trained model even if export fails
    report["onnx_error"] = str(exc)[:500]

report["total_minutes"] = round((time.time() - t_start) / 60, 1)
(WORK / "finetune_report.json").write_text(json.dumps(report, indent=1, default=str))
print(json.dumps(report, indent=1, default=str), flush=True)
