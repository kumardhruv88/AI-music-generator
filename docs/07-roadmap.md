# 07 — Master Build Plan (all features, step by step)

Revised 2026-12-19. This replaces the original roadmap, which assumed Docker, local GPUs and a three-package backend. The rules now are:
- **No heavy installs on developer laptops.**
- Light DSP runs on the API server in **numpy/scipy**.
- GPU models run on **hosted servers**: fal.ai and Modal (our own endpoints), plus Groq for LLMs.
- Every step is one or more small commits, **pushed straight away**, with CI green.

Legend: ✅ done · 🔨 in progress · ☐ to do

## 0. Feature inventory (what the site promises → plan)

| ID | Feature (site card) | Engine | Where it runs | Status |
|---|---|---|---|---|
| F01 | High-fi audio uploads | Decode/validate (soundfile, ffmpeg fallback), metadata, library | API | ☐ |
| F02 | AI analysis engine | Own DSP: BPM + beat grid, key + Camelot, LUFS, energy, sections; genre/mood tags (CLAP on Modal, later) | API (+ Modal) | ☐ |
| F03 | Continuous mix engine | Beat-matched transitions, EQ/filter sweeps, crossfades, LUFS mastering | API (numpy/scipy) | ☐ |
| F04 | Prompt-to-beat gen | ACE-Step 1.5 (fal → Replicate → Modal), LLM prompt enhancement | fal / Modal | ✅ (needs `FAL_KEY` for real audio) |
| F05 | Shazam AI recognition | Own landmark fingerprinting (Shazam-style) + catalogue index; AudD fallback (optional) | API + DB | ☐ (old friend's Space removed) |
| F06 | Voice-to-beat | Pitch tracking (YIN) → melody, tempo and key → ACE-Step audio-to-audio with a style prompt | API + fal | ☐ |
| F07 | Acoustic style transfer | Genre presets (renamed ✅) → ACE-Step audio-to-audio at user intensity; mix-profile chain | fal + API | ☐ |
| F08 | Rhythm-aligned lyrics | LLM gateway + guardrails + BPM-aware syllables | Groq | ✅ |
| F09 | Neural remix engine | Separation (Demucs) → regenerate or re-arrange stems per genre → mix | fal + API | ☐ |
| F10 | **AI Cover Studio** (new) | Search → upload → separate → Seed-VC in the user's voice → mix | fal + Modal | ☐ |
| F11 | **Sing My Song** (new) | F08 + F04 → separate → convert to the user's voice → mix | Groq + fal + Modal | ☐ |
| F12 | **Self-improving voice agent** (new) | Consent, quality, SECS scoring, bandit tuning, feedback, fine-tune graduation | API + Modal | ☐ |

Shared engines are built once and reused:
- **separation:** F09, F10, F11, F07
- **ACE-Step audio-to-audio:** F06, F07, F09
- **DSP core:** F02, F03, F05, F06, mixing for F10/F11
- **upload/library:** everything

## Phase A: Platform core ✅ (done)
| # | Step | Status |
|---|---|---|
| A.1 | Repo audit, cleanup, docs, `legacy-v0` tag | ✅ |
| A.2 | Settings, errors, logging, DB, storage, job system | ✅ |
| A.3 | LLM gateway (failover, breakers, cache, metrics), guardrails layers 1–4, Prompt Guard 2 | ✅ |
| A.4 | F08 lyrics + F04 generation + one-prompt song pipeline | ✅ |
| A.5 | API: health, lyrics, jobs, files, metrics, legacy `/generate-ai`; rate limits; request IDs | ✅ |
| A.6 | Frontend wiring: Lyrics + Beat Gen pages; style rename | ✅ |
| A.7 | CI (GitHub Actions) and Render blueprint | ✅ |

## Phase B: Uploads and DSP core (foundation for everything left)
| # | Step | Done when |
|---|---|---|
| B.1 | `automix.audio` DSP core: decode (soundfile; ffmpeg fallback for m4a/aac), mono/stereo, resample (scipy polyphase), peak/RMS/LUFS (pyloudnorm), fades | Unit tests on synthetic audio |
| B.2 | **F01** `POST /v1/files` upload: type/size/duration limits, content sniffing, metadata, SHA-256 dedupe; `GET /v1/files/{id}`; library listing by client | API tests |
| B.3 | Legacy `/upload` route + `api.js` → UploadPage works against our API | Page works locally |
| B.4 | Provider-reachable URLs for files (public URL in the cloud; data URI locally) | Tests |

## Phase C: Voice Studio (F10, F11, F12): user priority
Detailed plan and research: **[16-voice-studio-build-plan.md](16-voice-studio-build-plan.md)**.
| # | Step |
|---|---|
| C.1 | V1: voice models, quality analyser, reference builder, consent phrase (Groq Whisper), voice API |
| C.2 | V2: song search (Deezer → iTunes), `GET /v1/songs/search` |
| C.3 | V3: separation provider (fal Demucs + stem cache), Seed-VC client, mixer, Modal app + deploy workflow |
| C.4 | V4: `cover` job (F10), `voice_song` job (F11) |
| C.5 | V5: self-improving agent: bandit policy, evaluate-and-retry, feedback, insights |
| C.6 | V6: frontend: My Voice, AI Cover Studio (search bar), Sing My Song pages |

## Phase D: Analysis (F02)
| # | Step | Done when |
|---|---|---|
| D.1 | Onset strength (spectral flux) → tempo (autocorrelation + tempogram prior) → beat grid (Ellis dynamic programming) | ±2% BPM on a click/drum test set |
| D.2 | Key detection: STFT chroma → Krumhansl/Temperley profiles → key, mode, Camelot, confidence | ≥ 70% on the labelled fixtures |
| D.3 | Loudness (LUFS), energy curve, sections (novelty on a self-similarity matrix) | Tests |
| D.4 | `analyze` job + legacy `/analyze` → AnalyzePage works | Page works |
| D.5 | (Later) genre/mood/instrument tags with CLAP on Modal; heuristic labels until then | — |

## Phase E: Mix engine (F03)
| # | Step |
|---|---|
| E.1 | Transition planner: phrase-aligned cue points from the beat grid and sections; key compatibility (Camelot) |
| E.2 | Tempo match (WSOLA time-stretch in numpy, within ±8%) |
| E.3 | Renderer: EQ swap (low-cut/high-cut biquads), filter sweeps, equal-power crossfade, user knobs (bass, brightness, vocal, pan) |
| E.4 | Mastering: LUFS target (−14) + true-peak limiter |
| E.5 | `mix` job + legacy `/mix` → MixPage works |

## Phase F: Recognition (F05)
| # | Step |
|---|---|
| F.1 | Fingerprinting: spectrogram peaks → constellation hashes (anchor, target, Δt) |
| F.2 | Index in SQL (SQLite/Postgres) and matching with offset histogram voting; confidence |
| F.3 | Catalogue ingestion: every uploaded track is indexed; an optional bulk ingest CLI (YouTube allowed per the owner's decision) |
| F.4 | `POST /v1/recognize` + legacy `/recognize` → ShazamPage works; enrich matches with Deezer metadata (cover art) |
| F.5 | Accuracy harness: noisy 10 s clips → ≥ 90% top-1 on the catalogue |

## Phase G: Generative editing (F07, F09, F06)
| # | Step |
|---|---|
| G.1 | ACE-Step audio-to-audio provider (fal), with a strength/intensity mapping |
| G.2 | **F07** style transfer: preset → prompt + mix profile; `style_transfer` job; page wiring |
| G.3 | **F09** remix: separate → regenerate the backing in the target genre conditioned on the vocals → mix; tempo-match option; page wiring |
| G.4 | **F06** voice-to-beat: YIN pitch tracking → melody (MIDI export) + tempo/key → ACE-Step audio-to-audio; page wiring |

## Phase H: Production
| # | Step |
|---|---|
| H.1 | Object storage on Cloudflare R2 (generated audio survives restarts); presigned URLs |
| H.2 | Deploy: Render API (blueprint ✅), Neon Postgres, Modal apps; set `VITE_API_BASE_URL` in Vercel; **merge to `main` (no squash)** |
| H.3 | Auth (Supabase Auth or Clerk), `owner_id` on all data, per-user quotas |
| H.4 | Observability (Sentry, uptime, cost alerts), security review, load test |
| H.5 | Website copy matches reality (remove "StableAudio", "Wav2Vec2", "legendary producers" claims) |
| H.6 | Closed beta |

## Ways of working
- Order: the user's priority (Voice Studio) comes first after B, because B is its prerequisite. Then dependencies decide the order: D before E (the mixer needs beat grids); separation (C.3) before G.
- Every step is merged with: tests (offline, scripted providers), ruff clean, CI green, and a docs update when behaviour changes.
- Live checks against real providers are run by hand and their numbers recorded in the feature docs.
