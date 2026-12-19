# F02 — AI Audio Analysis

| | |
|---|---|
| **Page** | `AnalyzePage.jsx` |
| **Phase** | 1 · **Priority** P0 (the Mix planner depends on it) · **Estimate** 8 dev-days |
| **Old implementation** | librosa `beat_track` BPM, plus two GTZAN-trained HF models (`dima806` genre, `StanislavKo28` mood) on CPU, plus an HPSS "vocal" heuristic. Instruments and tags were never implemented. The custom notebook models never shipped. |

## User story
As a DJ or producer, I see a track's BPM, beat grid, key, genre, mood, instruments, vocals and energy within about 20 s, so I can decide how to mix or remix it.

## Pipeline (one `analyze` job, CPU)

| Step | Output field(s) | Method | Notes |
|---|---|---|---|
| 1 Load | — | Read `work/{id}.flac`, mono 22,050 Hz for MIR, 16/48 kHz for the embedding models | |
| 2 Beats and downbeats | `beat_times`, `downbeat_times`, `bpm` | **Beat This!** (MIT) | BPM = 60 / median inter-beat interval; fold into the 70–180 range using the genre prior |
| 3 Key | `key` ("A minor"), `camelot` ("8A"), `key_confidence` | CQT chroma (librosa) on the harmonic component (HPSS), then correlate with 24 rotated Krumhansl–Kessler / Temperley profiles | Confidence = margin between the best and second-best correlation |
| 4 Genre / mood / tags | `genre`, `genre_confidence`, `genre_top3`, `mood`, `tags`, `tag_scores` | **CLAP** zero-shot: one audio embedding per 10 s window (up to 6 windows), averaged; cosine similarity against text prompts such as "a {label} song"; softmax with temperature | The label sets are exactly the frontend keys (see [05](../05-api-contract.md)). Prompt text per label lives in `analysis/labels.yaml`. |
| 5 Instruments + vocals | `dominant_instrument`, `instrument_confidence`, `instruments_top3`, `has_vocals` | **AST AudioSet** logits for about 30 instrument classes plus "Singing" / "Speech" | `has_vocals` = mean "Singing" probability > threshold (calibrated on 50 labelled tracks) |
| 6 Energy + loudness | `energy`, `loudness_lufs` | pyloudnorm integrated LUFS + RMS + onset density → low/medium/high via calibrated thresholds | |
| 7 Structure (Phase 2) | `sections: [{start, end, label}]` | Self-similarity novelty on chroma/MFCC, snapped to downbeats; intro/outro detection | Needed by the Mix planner |

Results are cached in `analyses`, keyed by (`sha256`, `ANALYZER_VERSION`). Repeat requests return instantly.

## Build steps
1. `analysis/beats.py`: wrapper around Beat This! returning beats and downbeats. Fallback to librosa if the model fails.
2. `analysis/key.py`: chroma plus profile matching, a Camelot map, and unit tests on synthetic chords (C major triad → C major / 8B).
3. `analysis/tagging.py`: load the CLAP model once per container; batch the windows; label YAML; temperature calibration.
4. `analysis/instruments.py`: AST label subset mapping to frontend-friendly names (guitar, piano, drums, bass, synthesizer, strings, brass, vocals…).
5. `analysis/energy.py`: LUFS and thresholds.
6. `tasks/analyze.py` (Modal CPU function, 4 vCPU / 8 GB, models pre-baked in the image) reporting progress per step.
7. Compatibility `/analyze` route; `api.js` `analyzeFile` → `runJob("analyze")`.
8. **Evaluation harness** (`scripts/eval_analysis.py`) on a commercially usable eval set: about 100 FMA CC-BY tracks plus 30 in-house tracks hand-labelled by the team (BPM, key, genre). Track the metrics below in CI as a non-blocking report.

## Acceptance criteria / quality targets (v1)
| Metric | Target |
|---|---|
| BPM within 4% (Accuracy1 on the eval set) | ≥ 90% |
| Beat F-measure (mir_eval) | ≥ 0.85 |
| Key: MIREX weighted score | ≥ 0.65 |
| Genre top-3 contains the human label | ≥ 80% |
| p95 latency for a 4-min track (warm container) | ≤ 25 s; cold start ≤ 45 s |
| Response passes the AnalyzePage contract test | 100% |

## Improvements and new value
- Key and Camelot are added for harmonic mixing, and the Mix planner uses them.
- Downbeats and sections enable phrase-aligned DJ transitions.
- All models are commercially licensed, with a measured evaluation report instead of claimed accuracy.
- **UI improvements (Phase 3, small edits):**
  - show key and Camelot on the analysis card;
  - show a section timeline on the waveform;
  - add an "Export analysis (JSON/CSV)" button.
