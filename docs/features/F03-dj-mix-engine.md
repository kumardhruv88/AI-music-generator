# F03 — DJ Mix Engine v2

| | |
|---|---|
| **Page** | `MixPage.jsx` |
| **Phase** | 2 · **Priority** P0 (flagship feature) · **Estimate** 12 dev-days |
| **Old implementation** | `create_advanced_mix` in `hf_backend/app.py` |

## What the old engine did, and why it sounded wrong
| Step (old) | Problem |
|---|---|
| Stretch **both** tracks to the *average* BPM | Both songs change tempo for their whole length; artefacts throughout |
| Trim each track so it starts at its first beat | The mix starts mid-intro; no phrase awareness |
| Crossfade the **last N seconds of A** into the **first N seconds of B** | Transitions over A's fade-out and outro into B's silence or intro, often off the downbeat |
| Bass-swap with cos³/sin³ curves at 200 Hz | Good idea; keep it |
| `pan_a` / `pan_b` accepted but ignored; vocal boost is a crude band-pass | Dead parameters |
| LUFS -24 pre / -14 final + peak normalise | Peak normalisation is not a limiter, so it can pump loudness; no true-peak control |
| No key check | Clashing keys produce dissonant transitions |

## v2 design: planner → renderer

### 1. Inputs
Two `file_id`s plus the UI params `crossfade_duration` (0.5–15 s), `bass_boost`, `brightness`, `vocal_boost` (0–1) and `eq_transition`. Both tracks must be analysed (F02); the job runs the analysis first if it hasn't run.

### 2. Planner (`mixing/planner.py`, pure function, unit-testable)
1. **Master tempo = BPM of A.** Only B is time-stretched, and only if |ratio − 1| ≤ 8%. Beyond that, try half/double-time (for example 70 ↔ 140). If that still fails, fall back to an "echo-out" transition with no beat matching, and say so in the response.
2. **Transition length in bars:** `bars = clamp(round(crossfade_duration × bpm / 240), 4, 32)`, then snap to 4, 8, 16 or 32 bars. A 4-beat bar is 240/bpm seconds.
3. **Exit point in A:** the start of the last phrase (a 16- or 32-bar block of downbeats) that ends before A's outro or last 15%.
4. **Entry point in B:** the downbeat that begins the phrase after B's intro. If B has a DJ-friendly beat-only intro (low vocal and low harmonic energy), start at 0 instead so the intro plays under A.
5. **Key compatibility:** Camelot distance (same number, ±1, or A/B switch = compatible). If incompatible and the shift is ≤ 1 semitone, pitch-shift B by that amount (configurable). Otherwise keep the transition short (4 bars) to minimise the clash. Report `key_compatible`.
6. **Vocal clash avoidance (Phase 2b):** if both tracks have vocals in the overlap window, use stems (htdemucs) to fade A's vocals out in the first half of the transition.

The planner outputs a `MixPlan` (start times, stretch ratio, pitch shift, the EQ automation curves, length) and serialises it into the job result for debugging.

### 3. Renderer (`mixing/render.py`)
1. Load both tracks at 44.1 kHz **stereo** (the old engine was mono).
2. Pre-gain both tracks to -14 LUFS integrated.
3. Time-stretch **only B** with Rubber Band (pedalboard, GPL; decision L2), or librosa as the fallback. Pitch-shift if the plan calls for it.
4. **Sample-accurate alignment:** put B's entry downbeat exactly on A's exit downbeat. Refine the offset by cross-correlating onset envelopes within ±20 ms.
5. Transition automation over N bars:
   - **Bass swap:** low shelf/LR split at 180 Hz. A's lows are cut over the middle 1–2 bars, exactly when B's lows come in. That is the old cos³ idea, made bar-synchronous.
   - **Mids/highs:** equal-power crossfade over the full transition.
   - **Optional filter sweep** on A (HPF 20 → 400 Hz) when `eq_transition` is true.
6. Per-track tone from the UI sliders: `bass_boost` (low shelf up to +6 dB at 100 Hz), `brightness` (high shelf up to +6 dB at 8 kHz), `vocal_boost` (peaking EQ up to +4 dB at 2.5 kHz, or a vocal-stem gain if stems are available). Real shelving biquads replace the old "add filtered copy" approach.
7. Output = A up to the exit, the transition, then the rest of B.
8. **Master:** -14 LUFS integrated, **true-peak limiter at -1 dBTP** (4× oversampled look-ahead limiter in our own code, or pedalboard's Limiter), then 24-bit WAV plus 320 kbps MP3.

### 4. Verification (automated, runs on every mix)
- Re-run Beat This! over the transition window. The median beat offset between A's grid and B's grid must be under 15 ms, or the job is flagged with `alignment_warning`.
- Check that no sample exceeds -1 dBTP and that integrated loudness is within ±1 LU of the target.

## API
Job type `mix`. The result contains the legacy fields plus `transition`, `plan`, `warnings`. `target_bpm` = BPM of A, after the half/double-time fold.

## Build steps
1. Golden test fixtures: generate synthetic click tracks at 120/124/128/140 BPM with known downbeats, plus 4 CC-BY songs.
2. `planner.py` with exhaustive unit tests: tempo ratio rules, bar snapping, phrase selection, Camelot rules.
3. `stretch.py` wrapping Rubber Band and librosa behind one interface, with a quality-comparison script.
4. `transitions.py`: biquad shelf and peaking filters (RBJ cookbook), bass-swap, equal-power and filter-sweep curves.
5. `mastering.py`: LUFS, true-peak limiter.
6. `render.py` that assembles everything; progress callbacks per stage.
7. Modal CPU function (8 vCPU, 16 GB); stems via a GPU function if Phase 2b is enabled.
8. Verification step, then a **blind listening test**: 3 team members and 2 external DJs rate 20 v1 vs v2 mixes from 1 to 5.

## Acceptance criteria
- Beat alignment in the transition is under 15 ms median on all golden fixtures.
- No clipping; loudness -14 ± 1 LUFS; true peak ≤ -1 dBTP.
- The listening test scores v2 ≥ 4.0 on average and beats v1 on at least 80% of pairs.
- p95 render time for two 5-minute tracks ≤ 60 s (warm).
- The MixPage renders the result without code changes.

## New features enabled (Phase 3+, need UI work)
- **Transition style picker:** bass-swap, filter sweep, echo-out, cut.
- **Mix preview:** render only the transition window (about 30 s) in about 5 s before the full render.
- **Auto-DJ set (new feature N3):** order N tracks by Camelot + BPM compatibility (greedy TSP) and render a continuous set.
- Export a **cue sheet** with transition timestamps.
