"""Kaggle GPU kernel: pre-generate AutoMix's beat bank with ACE-Step 1.5 (2B turbo).

When the free live GPU (Hugging Face ZeroGPU) is out of quota, Beat Gen serves the closest
beat from this bank instead of failing. Each run renders a grid of genre x mood prompts with
a fitting tempo, key and instrument palette, as 30 s MP3s plus manifest.json.

SMOKE = True renders 3 beats (to check the install on the T4) before the full run.
"""

import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

SMOKE = False  # True renders 3 beats to check the install first
SECONDS = 30
BUDGET_S = 8.0 * 3600  # stop cleanly before Kaggle's session limit
WORK = Path("/kaggle/working")
OUT = WORK / "beats"
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path("/kaggle/temp/ACE-Step-1.5")

# genre: (bpm range, instrument palette, typical keys)
GENRES = {
    "trap": ((136, 150), "hard 808 bass, rolling hi-hats, snappy claps, dark synth bells",
             ["F minor", "C minor", "G minor"]),
    "boom bap": ((86, 94), "dusty breakbeat drums, chopped soul sample, upright bass, vinyl crackle",
                 ["A minor", "D minor", "E flat major"]),
    "lo-fi hip hop": ((72, 86), "mellow Rhodes chords, soft kick and snare, tape hiss, jazzy bass",
                      ["C major", "F major", "A minor"]),
    "uk drill": ((140, 144), "sliding 808s, skippy hi-hats, eerie choir, dark piano",
                 ["G minor", "C sharp minor", "F minor"]),
    "house": ((122, 126), "four-on-the-floor kick, offbeat hats, piano stabs, warm bass",
              ["A minor", "F minor", "G major"]),
    "techno": ((128, 134), "driving kick, rumbling bass, hypnotic synth sequence, metallic hats",
               ["A minor", "E minor"]),
    "afrobeats": ((100, 108), "log drums, shakers, bright guitar licks, warm bass",
                  ["D major", "G major", "B flat major"]),
    "reggaeton": ((92, 98), "dembow drum pattern, deep bass, plucked synths, latin percussion",
                  ["A minor", "B minor"]),
    "r&b": ((84, 96), "smooth Rhodes, live bass, crisp snaps, lush pads",
            ["D major", "E flat major", "B flat minor"]),
    "pop": ((108, 118), "punchy drums, bright synths, clean electric guitar, catchy hook",
            ["G major", "C major", "E major"]),
    "future bass": ((145, 155), "supersaw chords, wobbling sidechain, vocal chops, big claps",
                    ["F major", "D major"]),
    "drum and bass": ((172, 176), "fast breakbeats, reese bass, atmospheric pads",
                      ["F minor", "D minor"]),
    "cinematic": ((80, 100), "epic taiko drums, brass, soaring strings, choir",
                  ["D minor", "C minor"]),
    "indie rock": ((120, 132), "driving drums, jangly electric guitars, melodic bass",
                   ["E major", "A major"]),
    "bollywood": ((90, 105), "tabla, dholak, sitar, strings, harmonium",
                  ["A minor", "C major", "D minor"]),
    "dancehall": ((96, 104), "riddim drums, deep sub bass, skank chords, airy synths",
                  ["G minor", "C minor"]),
    "phonk": ((125, 135), "cowbell melody, distorted 808, Memphis vocal chops, drift vibe",
              ["F sharp minor", "C minor"]),
    "synthwave": ((100, 112), "retro analog synths, gated reverb drums, arpeggiated bass",
                  ["A minor", "E minor"]),
    "funk": ((104, 112), "slap bass, wah guitar, tight drums, brass hits",
             ["E minor", "G major"]),
    "jazz hop": ((84, 92), "brushed drums, upright bass, muted trumpet, piano",
                 ["B flat major", "F major"]),
    "ambient": ((60, 80), "evolving pads, soft piano, gentle textures, no drums",
                ["C major", "D major"]),
    "latin pop": ((96, 104), "acoustic guitar, congas, bright brass, reggaeton-tinged drums",
                  ["A minor", "D major"]),
}
MOODS = ["dark and moody", "chill and relaxed", "uplifting and energetic", "emotional and sad"]


def sh(*cmd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def plan() -> list[dict]:
    rng = random.Random(7)
    items = []
    for (genre, (bpms, palette, keys)), mood in itertools.product(GENRES.items(), MOODS):
        for variant in range(2):
            bpm = rng.randint(*bpms)
            key = keys[(variant + MOODS.index(mood)) % len(keys)]
            caption = (f"{mood} {genre} instrumental beat at {bpm} BPM in {key}, {palette}, "
                       "high quality studio mix")
            slug = f"{genre}-{mood.split()[0]}-{variant}".replace(" ", "-").replace("&", "n")
            items.append({"id": slug, "genre": genre, "mood": mood, "bpm": bpm, "key": key,
                          "caption": caption, "seed": rng.randint(1, 2**31 - 1)})
    rng.shuffle(items)  # an early stop still leaves every genre represented
    return items[:3] if SMOKE else items


# ── install: ACE-Step pins Python <3.13 and Kaggle's image is 3.13, so build the project's own
# environment with uv (it fetches Python 3.12 and the pinned torch), then re-run inside it. ──
start = time.time()
VENV_PY = SRC / ".venv" / "bin" / "python"
if os.environ.get("AUTOMIX_ACESTEP_VENV") != "1":
    if not SRC.exists():
        sh("git", "clone", "--depth", "1", "https://github.com/ace-step/ACE-Step-1.5", str(SRC))
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    subprocess.run(["uv", "sync", "-q"], check=True, cwd=SRC)
    os.environ["AUTOMIX_ACESTEP_VENV"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__])
print("python", sys.version.split()[0], flush=True)
sys.path.insert(0, str(SRC))
os.chdir(SRC)
sh(sys.executable, "-m", "acestep.model_downloader")

import torch

print("GPU:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported(), flush=True)

from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.llm_inference import LLMHandler

dit = AceStepHandler()
dit.initialize_service(project_root=str(SRC), config_path="acestep-v15-turbo", device="cuda")
llm = LLMHandler()  # not initialised: DiT only, our captions already carry bpm / key

manifest, failures = [], []
for n, item in enumerate(plan()):
    if time.time() - start > BUDGET_S:
        print("time budget reached; stopping", flush=True)
        break
    t0 = time.time()
    params = GenerationParams(caption=item["caption"], lyrics="[Instrumental]", instrumental=True,
                              bpm=item["bpm"], keyscale=item["key"], timesignature="4",
                              duration=SECONDS, inference_steps=8, shift=3.0, seed=item["seed"],
                              thinking=False, use_cot_metas=False, use_cot_caption=False,
                              use_cot_language=False)
    config = GenerationConfig(batch_size=1, audio_format="mp3")
    try:
        result = generate_music(dit, llm, params, config, save_dir=str(OUT / "tmp"))
        if not result.success:
            raise RuntimeError(result.error)
        src = Path(result.audios[0]["path"])
        dest = OUT / f"{item['id']}{src.suffix}"
        shutil.move(str(src), dest)
        manifest.append({**item, "file": dest.name, "duration": SECONDS,
                         "seconds_to_render": round(time.time() - t0, 1)})
        print(f"[{n}] {dest.name} in {time.time() - t0:.1f}s", flush=True)
    except Exception as exc:  # noqa: BLE001 - one bad render shouldn't sink the bank
        failures.append({"id": item["id"], "error": str(exc)[:300]})
        print(f"[{n}] FAILED {item['id']}: {exc}", flush=True)
    with open(WORK / "manifest.json", "w") as fh:
        json.dump({"model": "ACE-Step 1.5 turbo (2B)", "beats": manifest, "failures": failures},
                  fh, indent=1)

shutil.rmtree(OUT / "tmp", ignore_errors=True)
print(f"done: {len(manifest)} beats, {len(failures)} failures, "
      f"{(time.time() - start) / 60:.0f} min", flush=True)
