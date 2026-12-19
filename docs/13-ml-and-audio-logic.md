# 13 — ML and Audio Logic Reference

The algorithms behind every feature, at the level of detail needed to implement and review them. Feature docs explain *what* and *why*; this one explains *how*.

## 1. Audio fundamentals used everywhere
| Concept | Our convention |
|---|---|
| Working sample rates | 44,100 Hz stereo for rendering; 22,050 Hz mono for MIR features; 16 kHz / 48 kHz as each model requires (resample with `soxr` via librosa) |
| Bars and beats | 4/4 assumed (v1). One bar = 4 beats = 240 / BPM seconds. A phrase = 8 or 16 bars. |
| Loudness | ITU-R BS.1770 integrated LUFS (pyloudnorm). Streaming target -14 LUFS, true peak ≤ -1 dBTP |
| dB ↔ gain | `g = 10^(dB/20)` |
| Equal-power crossfade | `out = a·cos(θ) + b·sin(θ)`, θ: 0 → π/2. Power stays constant for uncorrelated signals. (The old engine used cos²/sin², which is an equal-*gain* curve and dips about 3 dB in the middle.) |

## 2. Beat, downbeat and tempo
1. **Beat This!** returns beat and downbeat times directly (transformer on a mel spectrogram, no DBN post-processing).
2. BPM = 60 / median(diff(beats)), taken over the middle 80% of the track to ignore intros and outros.
3. **Octave correction:** if BPM < 70 and the genre prior says fast, double it; if BPM > 180, halve it. The prior comes from F02 genre or, if absent, the range 70–180.
4. **Tempo stability:** the coefficient of variation of the inter-beat intervals. Above 4%, the track is flagged `variable_tempo`, and the mix planner then uses only local tempo around the transition.
5. Fallback: `librosa.beat.beat_track` with `start_bpm` = the prior.

## 3. Key detection (Krumhansl–Schmuckler, upgraded)
1. Separate the harmonic component (`librosa.effects.hpss`, margin 3) to remove drums.
2. CQT chroma (`chroma_cqt`, 36 bins per octave folded to 12), frames weighted by RMS; sum over time to get a 12-dimensional profile `p`; normalise.
3. Correlate `p` with the 12 rotations of a **major** and a **minor** template (Krumhansl–Kessler, or Temperley 2007, which works better for pop/EDM; pick per eval set) → 24 scores.
4. `key` = argmax. Confidence = (best − second) / best.
5. Camelot mapping, e.g. C major = 8B, A minor = 8A, G major = 9B, E minor = 9A. Compatible keys: same code, ±1 number with the same letter, or the same number with the other letter.
6. **Evaluation:** the MIREX weighted score (1.0 exact; 0.5 fifth; 0.3 relative; 0.2 parallel).

## 4. Zero-shot tagging with CLAP
- Audio embedding `e_a` from 10-second windows (CLAP expects 48 kHz), averaged and L2-normalised.
- For each label, a text embedding `e_t` from several prompt templates ("a {label} song", "{label} music", "a track in the {label} genre"), averaged and normalised.
- `logits = 100 · e_a · e_tᵀ`; `probs = softmax(logits / T)` within each label group (genre, mood). Tags are multi-label: a sigmoid on calibrated logits with per-tag thresholds.
- **Calibration:** choose `T` and the thresholds on our 130-track eval set by maximising macro-F1. Commit them in `labels.yaml`.
- **Upgrade path (Phase 5):** a linear probe (logistic regression) on CLAP embeddings, trained with commercially usable labelled data and user corrections. It is cheap, CPU-trainable and usually +10–20 points over zero-shot.

## 5. Instrument and vocal detection with AST
- AST AudioSet gives 527 class probabilities per 10.24 s window, max-pooled over windows.
- A label map from AudioSet classes to UI instruments: Guitar, Electric guitar, Acoustic guitar → "guitar"; Piano, Electric piano, Keyboard → "piano"; Drum kit, Drum machine → "drums"; Bass guitar → "bass"; Synthesizer → "synth"; Violin, Cello, String section → "strings"; Brass instrument, Trumpet → "brass"; Saxophone → "sax"; Singing, Male singing, Female singing, Rapping → "vocals".
- `has_vocals` = P(Singing ∪ Rapping) > τ, with τ calibrated. When stems exist (F09), use vocal-stem RMS above -35 dBFS for more than 20% of the time instead.

## 6. Energy
`energy_score = 0.5·z(LUFS) + 0.3·z(onset_density) + 0.2·z(spectral_centroid)`, with z-scores against the eval-set distribution. low < -0.5 ≤ medium ≤ 0.5 < high.

## 7. Mix planning and rendering (F03)
- **Stretch ratio** `r = bpm_A / bpm_B`; allowed if |r − 1| ≤ 0.08. Otherwise try `2r` or `r/2`.
- **Phrase grid:** downbeats indexed `d_0…d_n`; phrase starts are `d_k` where `k mod 16 == k0`. `k0` is chosen to maximise the novelty-curve peaks that coincide with phrase starts. That aligns with real song sections.
- **Exit and entry:** `t_exit` = the latest phrase start in A where `t_exit + L ≤ outro_start(A)`, with `L = bars·240/bpm_A`. `t_entry` = B's first phrase start after its intro, or 0 if the intro is beat-only.
- **Alignment refinement:** cross-correlate onset envelopes of A[t_exit : t_exit+4 bars] and stretched B[t_entry : …] within ±20 ms; apply the sub-sample shift with fractional delay (sinc interpolation).
- **Filters:** RBJ Audio EQ Cookbook biquads (low shelf, high shelf, peaking, 4th-order Linkwitz–Riley crossover at 180 Hz for the bass swap, so `low + high` sums flat).
- **Bass swap curve:** A's low band gain is 1 until the midpoint − 1 bar, then a cosine down to 0 over 2 bars; B's low band is the mirror image. Mids and highs use the equal-power curve over the whole transition.
- **Limiter:** look-ahead 5 ms, attack 1 ms, release 100 ms, 4× oversampled peak detection, ceiling -1 dBTP.

## 8. Fingerprinting (F05)
- Parameters: sample rate 11,025; window 1024 (Hann); hop 256; log-magnitude spectrogram; peaks from a 2-D max filter of 15×15 with a floor at the 70th percentile per frame; fan-out 10; target zone Δt ∈ [1, 64] frames, |Δf| ≤ 64 bins.
- Hash: `(f1 >> 1) << 15 | (f2 >> 1) << 6 | (dt - 1)`. That is 9 + 9 + 6 = 24 bits: frequency bins 0–512 are halved to 0–256, and dt ∈ [1, 64] is stored as 0–63. Bit 9 of a halved bin (value 256) is clipped to 255. Store `(hash, song_id, t1)`.
- Match: histogram of `t_db − t_query` per song; score = peak bin count. Accept if score ≥ 15, score ≥ 3 × the runner-up, and score / query_hashes ≥ 0.05.
- Speed robustness: query at speed factors {0.98, 1.0, 1.02} by resampling the query, and keep the best.

## 9. Generation (F04, F06, F07, F09) with ACE-Step 1.5
| Task | ACE-Step `task_type` | Key inputs |
|---|---|---|
| Text → music | `text2music` | caption, lyrics, `audio_duration`, bpm/key in the caption or metadata, `inference_steps` (turbo: 8), seed |
| Style transfer | `cover` | `src_audio`, caption, `audio_cover_strength` (0–1; lower means a stronger restyle) |
| Remix / vocal → beat | `lego` (Vocal2BGM) | `src_audio` = vocal stem, caption = genre recipe |
| Extend / fix a section | `complete` / `repaint` | `repainting_start`, `repainting_end` |
| Stems from generated audio | `extract` | — |

- Prompt-builder template: `"{genre}, {subgenre}, {mood} mood, {bpm} BPM, key of {key}, {instruments}, {production descriptors}"`. Lyrics use `[Verse]`, `[Chorus]`, `[Bridge]` and similar tags.
- The **LM planner** (0.6B/1.7B) turns short prompts into a rich caption plus song structure. Enable it for short prompts and disable it when the user supplies a detailed caption, to save time.
- Seeds are logged for reproducibility. "Variations" uses `batch_size` 2–4 with different seeds.

## 10. Hum → MIDI (F06)
1. basic-pitch gives note events `(onset, offset, pitch, amplitude)`; drop notes shorter than 80 ms or with amplitude < 0.3.
2. Tempo: Beat This! on the hum's onset envelope, or the user's BPM. Quantise onsets to 1/16 with swing 0. Merge repeated notes closer than 1/32.
3. Key-fit: run the key detector from §3 on the note histogram; snap out-of-scale notes to the nearest scale degree when that is ≤ 1 semitone away.
4. Render with FluidSynth (General MIDI program for the chosen instrument), then hand the result to ACE-Step `cover` as described in §9.

## 11. Evaluation datasets (commercially safe)
| Use | Data |
|---|---|
| BPM / beats / key / genre eval | 100 FMA tracks filtered to **CC-BY / CC0**, plus 30 in-house tracks labelled by the team (two annotators; disagreements resolved) |
| Recognition eval | 200 clips from catalogue songs: clean, plus +noise, plus phone re-recordings |
| Generation eval | 30 fixed prompts (the 7 UI presets plus 23 diverse ones); panel ratings, CLAP prompt-adherence score, BPM-accuracy check via F02 |
| Drum patterns (beat sketching) | Groove MIDI Dataset (CC BY 4.0) |
