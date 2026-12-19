# 02 — Review of the Training Notebooks (`notebooks/kaggle/`)

> **Verdict: reuse no notebook, no trained artefact and none of these datasets for the product.** Keep only the *ideas* listed at the end.

## Findings that apply to all six notebooks

- **No notebook has saved outputs.** No accuracy was ever measured. The figures in the README ("~78% genre", "85–92% beat") are guesses.
- **No weights exist.** `.h5` files are gitignored and absent. Only scaler/label `.pkl` files remain, which are useless without their models.
- **Same weak design everywhere:** small dense (MLP) Keras networks on averaged librosa features (MFCC/chroma/spectral stats, 22,050 Hz, hop 512). No CNNs, no sequence models, no post-processing.
- **Circular labels:** beat "ground truth" is mostly `librosa.beat.beat_track` output, so the model can at best imitate librosa.
- **Data leakage:** random frame-level or segment-level splits put pieces of the same song in train and test. Scalers are fit before the split.
- **Licensing:** most datasets used are research or non-commercial only.

## Notebook by notebook

| Notebook | Goal | Datasets (licence) | Main problems | Product feature | Replace with |
|---|---|---|---|---|---|
| `AutoMixAI_Training.ipynb` | Beat detection v1 (per-frame beat / no beat) | Ballroom (research only), FMA-small (mixed CC, some NC) | librosa-generated labels; no temporal context; ~5% positive class makes "accuracy" meaningless; unshuffled validation tail | Beat grid, BPM | **Beat This!** beat/downbeat tracker |
| `AutoMixAI_Training_v2.ipynb` | Beat detection v2 (43-dim features, deeper MLP) | GTZAN (copyrighted, research only), Hainsworth (manual download, likely missing) | Scaler fit before split; same-song leakage; 43-feature model is incompatible with the 16-feature inference code | Beat grid, BPM | Beat This! |
| `AutoMixAI_GiantstepsKey_Training.ipynb` | 24-class key detection | GiantSteps Key (annotations open; audio = Beatport previews, copyrighted) | **When an audio file is missing it trains on random noise with the real label**; ~540 samples for 24 classes | Key, Camelot, harmonic mixing | Chroma (CQT) + key-profile template matcher (v1); open CNN key model (v2) |
| `AutoMixAI_Combined_Training.ipynb` | Beat + key + "instrument" | Ballroom, FMA, MedleyDB (CC BY-NC-SA), GiantSteps | Key annotation glob finds nothing, so **the key model never trains**; wrong metric; f-string crash; instrument part never written | — | Discard |
| `GenreClassifier_Training.ipynb` | 10-genre GTZAN classifier | GTZAN `features_3_sec.csv` | Severe leakage (3-s segments of the same clip in train and test, plus GTZAN duplicates); 10 dated genres; train/serve feature skew | Genre badge | **CLAP** zero-shot or embeddings + small head trained on commercially usable data |
| `MultiTask_Audio_Training.ipynb` | Drums (4 classes), NSynth instruments (3 families), onset, tags, "song metadata", MIDI drum patterns | Kaggle drum kit (unknown), NSynth (CC BY 4.0), FSDKaggle2019 (mixed CC), MagnaTagATune (NC), scraped lyrics dataset (no licence), Lakh MIDI (CC BY 4.0) | Onset model has circular labels; only 3 of 11 NSynth families loaded; tag synonyms not merged; `midi_patterns.pkl` holds un-quantised onsets in absolute seconds | Instruments, tags/mood, beat patterns | CLAP / PANNs for tags and instruments; **Groove MIDI Dataset** (CC BY 4.0) for drum patterns |

`scripts/download_hainsworth.py` (actually downloads the SMC corpus), `scripts/giantsteps_audio_download.py` (scrapes Beatport previews; legally risky) and `backend/app/data/*` (a duplicate of the v1 pipeline, plus a MedleyDB loader for non-commercial data) are not needed either.

## Ideas worth keeping

1. The **24-key / Camelot** output format, for harmonic mixing.
2. The concept of a **drum-pattern library**, rebuilt from Groove MIDI and quantised to 16th-note steps.
3. The **tag vocabulary**, after merging synonyms ("male vocal" = "male voice" = "man").
4. Per-genre **BPM ranges** from `beat_generator.py`, used as defaults and sanity priors.

## If we train our own models later (Phase 4+)

- Use only datasets that allow commercial use: FMA (CC-BY subset only), NSynth, FSD50K (CC-BY clips), Groove MIDI, or our own users' audio with consent.
- Split by **artist/track**, never by frame or segment.
- Commit an evaluation report (`mir_eval` for beats, MIREX weighted score for key) alongside every model, and version weights in a model registry (an HF model repo or R2 bucket).
- Train on Kaggle or Colab free GPUs. Fine-tune pretrained embeddings (CLAP/MERT) rather than training MLPs from scratch.
