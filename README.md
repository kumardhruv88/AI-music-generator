<div align="center">

# AutoMixAI

**An AI music studio that runs entirely on free infrastructure.**

Analyse tracks, mix them like a DJ, generate songs from a sentence, turn a hum into a beat,
restyle and remix songs, and sing any song in your own voice.

[![CI](https://github.com/kumardhruv88/AI-music-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/kumardhruv88/AI-music-generator/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)
![React](https://img.shields.io/badge/react-19-61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![Tests](https://img.shields.io/badge/tests-335-brightgreen)

[Live app](https://ai-music-generator-blond.vercel.app) ·
[API health](https://automix-api.onrender.com/health) ·
[API docs](https://automix-api.onrender.com/docs) ·
[Engineering docs](docs/README.md)

</div>

---

## Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Workflows](#workflows)
4. [Models](#models)
5. [Datasets and training](#datasets-and-training)
6. [AI engineering](#ai-engineering)
7. [Design decisions](#design-decisions)
8. [Tech stack](#tech-stack)
9. [Getting started](#getting-started)
10. [Configuration](#configuration)
11. [API overview](#api-overview)
12. [Testing and CI](#testing-and-ci)
13. [Deployment](#deployment)
14. [Repository layout](#repository-layout)
15. [Licences and attribution](#licences-and-attribution)

---

## Features

| Area | Feature | What it does | Runs on |
| --- | --- | --- | --- |
| **Core** | Upload and library | Upload audio (WAV, MP3, FLAC, M4A, WebM), deduplicated by SHA-256 | API server |
| | Track analysis | BPM, beat grid, downbeats, key with Camelot code, loudness (LUFS), energy, genre, mood, instruments, vocals | API server (DSP + ONNX on CPU) |
| | DJ mix | Beat-matched, phrase-aligned transitions with bar-synced EQ swaps | API server |
| | Song recognition | "What's this song?" from a short microphone clip | Shazam API (free plan) |
| **AI Lab** | Music generation | Instrumental or full song from a text prompt | ACE-Step 1.5 on a free GPU |
| | AI lyrics | Structured lyrics with canonical `[Verse]` / `[Chorus]` sections | LLM gateway (Groq, Gemini, ...) |
| | Voice-to-beat | Hum a melody or beatbox a groove and get a full arranged beat plus MIDI | API server, optional GPU |
| | Style transfer | Replay a song in another genre (dark trap, soul hip-hop, French house, cinematic) | ACE-Step Audio2Audio, studio fallback |
| | Remix | Keep the vocal, replace the instrumental with a new genre at a matched tempo | Separator + generator, studio fallback |
| **Voice Studio** | My Voice | Consent-gated voice profile from short takes, with a quality gate per take | API server + Whisper |
| | AI Cover Studio | Search any song worldwide, get its full audio automatically (or a 30 s quick test, or upload), and hear it sung in your voice | Seed-VC on a free GPU |
| | Sing My Song | Prompt → lyrics → AI song → sung in your voice | LLM + ACE-Step + Seed-VC |
| | Self-improving agent | Learns the best conversion settings per voice from your ratings | API server |

Every GPU feature has an on-server fallback, so the app keeps working when the free GPU quota
runs out. Results are labelled with the engine that produced them.

---

## Architecture

```mermaid
flowchart LR
    subgraph Client["Browser · Vercel"]
        UI["React 19 SPA<br/>WaveSurfer · Three.js"]
    end

    subgraph API["FastAPI · Render (free)"]
        R["Routers<br/>/v1/*"]
        MW["Middleware<br/>request IDs · rate limits · CORS"]
        J["Job service<br/>thread pool + DB state"]
        subgraph Core["On-server compute (numpy / scipy / ONNX)"]
            AN["Analysis<br/>rhythm · key · tagger + heads"]
            MX["DJ mix engine"]
            VB["Voice-to-beat<br/>transcribe · arrange · synth"]
            ST["Studio DSP<br/>grid · chords · backing · lite split"]
            AG["Voice agent<br/>Thompson sampling"]
        end
        GW["LLM gateway<br/>routing · retries · breakers · cache"]
        GR["Guardrails<br/>sanitise · detect · isolate · validate"]
        DB[("SQLite / Postgres<br/>files · jobs · voices · renders")]
        FS[("File storage<br/>local · S3/R2-ready")]
    end

    subgraph Remote["Free remote compute"]
        HF["Hugging Face ZeroGPU Spaces<br/>ACE-Step · separator · Seed-VC"]
        LLM["Groq · Gemini · OpenRouter · Ollama"]
        SZ["Shazam (RapidAPI)"]
        CAT["iTunes · Deezer search"]
    end

    subgraph Train["Offline training"]
        KG["Kaggle kernels<br/>features → heads"]
        GH["GitHub Actions<br/>ONNX export"]
    end

    UI -->|REST + polling| MW --> R
    R --> J --> Core
    R --> GR --> GW --> LLM
    J --> HF
    R --> SZ
    R --> CAT
    J --> DB
    Core --> FS
    KG -.->|"genre_head.npz<br/>instrument_head.npz"| AN
    GH -.->|"efficientat_*.onnx"| AN
```

**Principles**

- **Thin API, remote GPUs.** The API server has 0.1 CPU and 512 MB RAM. Heavy models run on
  free hosted GPUs. Everything the server does itself is plain numpy, scipy or a small ONNX model.
- **Composition root.** [`container.py`](backend/src/automix/container.py) builds every service
  from settings once at startup. Routes never construct services, and tests swap in fakes
  through the same factory.
- **Providers behind protocols.** Music, separation, voice conversion, LLMs and song search each
  sit behind a small interface with ordered failover. Switching between free, paid and
  self-hosted is a configuration change.
- **Graceful degradation.** A GPU quota error is turned into a readable warning, and the job falls
  back to the on-server engine instead of failing.

---

## Workflows

### Async jobs

Generation takes 20–120 s, so long-running work is a job: submit, then poll.

```mermaid
sequenceDiagram
    autonumber
    participant UI as Frontend
    participant API as FastAPI
    participant JS as JobService
    participant P as Provider (GPU / DSP)
    participant DB as Database

    UI->>API: POST /v1/jobs {type, params}
    API->>API: validate params (Pydantic) + precheck (rate limit, ownership)
    API->>JS: submit
    JS->>DB: insert job (queued)
    API-->>UI: 202 {job_id}
    JS->>P: run handler in thread pool
    loop progress
        P-->>JS: ctx.progress(pct, stage)
        JS->>DB: update job
        UI->>API: GET /v1/jobs/{id}
        API-->>UI: {status, progress, stage}
    end
    P-->>JS: result (file ids, metadata, warnings)
    JS->>DB: job succeeded + result
    UI->>API: GET /v1/jobs/{id}
    API-->>UI: {status: succeeded, result}
```

### Track analysis

```mermaid
flowchart LR
    A[Upload] --> B{"Cached?<br/>sha256 + analyser version"}
    B -->|yes| Z[Return cached result]
    B -->|no| C[Decode + resample]
    C --> D["Rhythm<br/>spectral flux → tempo prior → DP beat tracker → downbeats"]
    C --> E["Tonal<br/>chroma → Krumhansl key → Camelot"]
    C --> F["Loudness<br/>ITU-R BS.1770 LUFS → energy"]
    C --> G["Tagger<br/>numpy log-mel → EfficientAT ONNX<br/>→ probs[527] + embedding[960]"]
    G --> H["Trained heads<br/>genre (FMA) · instruments + voice (OpenMIC)"]
    G --> I["AudioSet mapping<br/>mood · free tags · regional genres"]
    D & E & F & H & I --> J[Result + cache]
```

### DJ mix

A pure planner turns two analyses into a `MixPlan`. The renderer then executes it:

1. **Tempo.** Track A keeps its tempo. Only B's overlap is time-stretched (WSOLA), and only within
   ±8%. Otherwise B is tried at half or double time before beat matching is dropped.
2. **Phrasing.** The transition is a whole number of bars (1–32). A is left on a phrase boundary
   and B enters on its first downbeat.
3. **Transition.** A Linkwitz-Riley low/high split. A's lows hand over to B's within one beat at
   the middle of the transition, so two kick drums never play at full level together. Highs
   crossfade over the whole overlap.
4. **Master.** The output is mastered to −14 LUFS with a −1 dB peak ceiling, with optional bass and
   brightness controls.

### Voice Studio (cover)

```mermaid
flowchart TD
    S["Pick a song<br/>(search or upload)"] --> SEC[Choose a section ≤ 60 s]
    SEC --> SEP{"Stems cached?"}
    SEP -->|no| SPLIT["Separate vocals / music<br/>(GPU Space)"]
    SEP -->|yes| REF
    SPLIT --> REF["Build reference<br/>cleanest voiced seconds from the user's takes"]
    REF --> ARM["Agent picks settings<br/>Thompson sampling over presets"]
    ARM --> VC["Seed-VC singing conversion"]
    VC --> SC{"Speaker similarity<br/>≥ threshold?"}
    SC -->|"no, attempts left"| ARM
    SC -->|yes| MIX["Match vocal loudness · mix on original music · master"]
    MIX --> OUT[Render + A/B player]
    OUT --> RATE["User rating + tags"]
    RATE -->|"Beta posterior update"| ARM
```

**Voice consent.** No one can clone a voice that is not theirs. Before any sample is accepted, the
user reads a phrase containing random code words, and Whisper must transcribe it closely,
including every code word. A pre-recorded clip of someone else cannot contain today's words.
Every take then passes a quality gate (voiced seconds, estimated SNR, clipping, silence) with
specific feedback ("move back or lower the input gain") before it can shape the voice.

**Self-improving agent.** Each voice keeps a Beta posterior per conversion preset, and new
voices start from a pooled, capped prior learned from all other voices. Ratings give fractional
rewards. A re-rating first withdraws the old evidence, so a user cannot inflate one preset.

### Voice-to-beat

```mermaid
flowchart LR
    V[Hum / whistle / beatbox] --> P["Pitch track<br/>batched ACF + parabolic interpolation"]
    V --> O["Onsets → kick / snare / hat<br/>by spectral shape"]
    P --> N["Notes → tuning correction<br/>→ 16-step grid → key fit"]
    N --> C["Chords fitted bar by bar<br/>to agree with the melody"]
    O --> G[Groove replaces the genre pattern]
    C & G --> AR["Arrange: drums · 808/bass · chords<br/>· melody on chosen instrument"]
    AR --> R1["sketch: band-limited numpy synth"]
    AR --> R2["ai: ACE-Step instrumental in the same key/tempo<br/>+ melody locked to its downbeats"]
    R1 & R2 --> OUT[WAV + MIDI]
```

---

## Models

| Task | Model | Where it runs | Licence |
| --- | --- | --- | --- |
| Music and song generation | ACE-Step 1.5 (XL-turbo) | Free HF ZeroGPU Space; fal / Replicate / self-hosted as optional fallbacks | MIT code (weights licence being confirmed) |
| Style transfer | ACE-Step v1 3.5B Audio2Audio | Free HF ZeroGPU Space | Apache-2.0 |
| Vocal separation | MDX / Roformer models via python-audio-separator | Free HF ZeroGPU Space; Demucs on fal optional | MIT code |
| Singing voice conversion | Seed-VC (singing, f0-conditioned) | Free HF ZeroGPU Space; Modal app optional | GPL-3.0 (run as a remote service) |
| Audio tagging | EfficientAT MobileNetV3 `mn10_as` (AudioSet, 527 classes) | **ONNX on the API CPU** | MIT code |
| Genre head | **Ours.** Linear / MLP on tagger features, FMA genres | **numpy on the API CPU** | Ours |
| Instrument + voice head | **Ours.** Multi-label on tagger features, OpenMIC-2018 | **numpy on the API CPU** | Ours |
| Lyrics and prompt expansion | GPT-OSS 120B / 20B (Groq), Gemini 2.5 Flash, Llama 3.3 70B (OpenRouter), Qwen 3 (Ollama) | Free API tiers | Provider terms |
| Prompt-injection classifier | Llama Prompt Guard 2 (86M) | Groq | Llama licence |
| Consent check | Whisper large-v3-turbo | Groq | MIT |
| Beat, key, loudness, pitch | Classic DSP (no model) | API CPU | Ours |

**On-server tagger.** The EfficientAT model is exported to ONNX by a
[GitHub Actions workflow](.github/workflows/export-tagger.yml). It runs with onnxruntime on CPU
behind a numpy re-implementation of its torch mel front end. The export ships a reference
waveform with torch's mel spectrogram, probabilities and embedding, and the tests check parity to
1e-3, so the server needs no torch, no GPU and no paid API.

---

## Datasets and training

The zero-shot AudioSet mapping is a good start, but AudioSet labels were never meant for music
genre or instrument recognition. We train our own heads on top of the tagger using free Kaggle
compute. Only learned weights are shipped; no audio is redistributed.

| Dataset | Used for | Size used | Licence handling |
| --- | --- | --- | --- |
| [Free Music Archive (FMA)](https://github.com/mdeff/fma) `small` + `medium` | Genre head | Tracks under commercial-use licences only, with FMA's artist-filtered train / val / test splits | Kept: CC BY, CC BY-SA, CC BY-ND, CC0, public domain. Dropped: every NonCommercial licence and "common law protection" recordings |
| [OpenMIC-2018](https://github.com/cosmir/openmic-2018) | Instrument + voice head (20 classes) | All 20,000 ten-second clips, official split, partial labels masked | CC BY 4.0 |
| [AudioSet](https://research.google.com/audioset/) | Pretraining of the EfficientAT backbone (not by us) | — | Labels CC BY 4.0 |

```mermaid
flowchart LR
    subgraph K1["Kaggle kernel 1 · features (CPU)"]
        D1[(FMA medium)] --> L["Decode · mono · 32 kHz"]
        D2[(OpenMIC-2018)] --> L
        L --> T["Production tagger code<br/>(cloned from this repo)"]
        T --> F["embedding[960] + probs[527]<br/>per clip, float16"]
    end
    subgraph K2["Kaggle kernel 2 · train"]
        F --> X["x = embedding ⊕ log(probs + 1e-4)<br/>standardised"]
        X --> GS["Grid: linear vs MLP(256) × weight decay<br/>AdamW · early stopping on validation"]
        GS --> EV["Test-split metrics vs the<br/>old AudioSet mapping"]
        EV --> NPZ["genre_head.npz · instrument_head.npz<br/>metrics.json · report.md"]
    end
    NPZ --> APP["backend/.../models/ → numpy inference"]
```

**Why this design**

- **Train/serve parity.** Kernel 1 imports the same tagger module the API runs, so training
  features match serving features exactly.
- **Tiny heads.** The heads are a few hundred KB, and inference costs about a millisecond in numpy
  on the 0.1-CPU server.
- **Honest evaluation.** Hyperparameters are picked on validation data: FMA's artist-filtered
  split, and a track-grouped 15% of OpenMIC train so that no track leaks into its own validation
  set. Scores are reported once, on the untouched test splits, next to the zero-shot baseline the
  API used before. A head ships only if it beats that baseline.
- **Imbalance and partial labels.** Genre uses square-root-balanced class weights. Instruments use
  a masked BCE loss, because OpenMIC annotates only some instruments per clip, plus per-class
  thresholds tuned for F1 on validation.
- **Best of both.** Mood, free-form tags and fine regional genres (Bollywood, Carnatic, Afrobeats,
  ...) still come from AudioSet. When AudioSet's pick refines the head's broad genre (rock → metal,
  electronic → drum & bass), the finer label is kept.

Scripts: [`infra/kaggle/features`](infra/kaggle/features/extract_features.py),
[`infra/kaggle/train_heads`](infra/kaggle/train_heads/train_heads.py). Shipped artefacts and
their test-split scores are documented in
[`backend/src/automix/analysis/models`](backend/src/automix/analysis/models/README.md).

---

## AI engineering

Every LLM call goes through one gateway and one set of guardrails
([docs/15](docs/15-ai-engineering.md)).

| Concern | Implementation |
| --- | --- |
| **LLM gateway** | One entry point. A task tier (`quality` / `fast`) selects each provider's model, with ordered failover Groq → Gemini → OpenRouter → Ollama over a single OpenAI-compatible client |
| **Resilience** | Jittered exponential backoff on transient errors, per-provider circuit breakers, and timeouts. The music providers use the same primitives |
| **Output validation** | A caller-supplied parser turns raw text into a typed value. Invalid output counts as a failure and triggers a retry or failover |
| **Guardrails (input)** | Unicode normalisation; control, zero-width and bidi stripping; length caps; pattern-based injection and policy detection |
| **Prompt-injection classifier** | Layer 2: Llama Prompt Guard 2 scores the text. Fail-open or fail-closed is configurable |
| **Prompt isolation** | Untrusted text is wrapped in tagged delimiters and the system prompt treats it as data |
| **Cost and tokens** | Input budget enforcement, per-task `max_tokens`, and a TTL cache for repeatable calls. Short music prompts are expanded by a cached, low-temperature, fast-tier call instead of ACE-Step's paid "thinking" mode. Long prompts skip the LLM entirely |
| **Observability** | `GET /v1/metrics/ai` reports p50 / p95 latency, errors, cache hits and tokens per provider and model. Logs are JSON lines with request IDs |
| **Abuse limits** | Sliding-window rate limits per endpoint and client IP, plus upload size and duration caps |

---

## Design decisions

Architecture decision records live in [`docs/adr`](docs/adr):

| ADR | Decision |
| --- | --- |
| [001](docs/adr/ADR-001-rebuild-backend-from-scratch.md) | Rebuild the backend from scratch rather than patch the inherited one |
| [002](docs/adr/ADR-002-modal-for-compute.md) | Remote GPU compute; the API server stays thin |
| [003](docs/adr/ADR-003-ace-step-for-generation.md) | ACE-Step for music generation (open weights, lyrics support) |
| [004](docs/adr/ADR-004-postgres-job-state-no-redis.md) | Job state in the database, no Redis or queue broker |
| [005](docs/adr/ADR-005-hybrid-recognition.md) | Hybrid song recognition |
| [006](docs/adr/ADR-006-r2-object-storage.md) | S3-compatible object storage |
| [007](docs/adr/ADR-007-voice-conversion-engine.md) | Seed-VC for singing voice conversion |

Some other decisions:

- **DSP before models.** Beat tracking, key, chords, pitch, separation fallback and synthesis are
  hand-written numpy. They run instantly on a free server and are deterministic in tests.
- **No sample packs or SoundFonts.** Every instrument in the sketch engine is band-limited
  additive or subtractive synthesis, so there is nothing to license and nothing to download.
- **Consent as a feature.** Voice cloning is gated on live spoken consent and owner-only access,
  not on a terms-of-service checkbox.

---

## Tech stack

| Layer | Technologies |
| --- | --- |
| Frontend | React 19, Vite, WaveSurfer.js, Three.js / React Three Fiber, Lenis, lucide-react |
| API | Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2, httpx, Uvicorn |
| Audio and ML on CPU | numpy, scipy, soundfile, pyloudnorm, onnxruntime, ffmpeg (static) |
| Training | Kaggle notebooks, PyTorch, scikit-learn |
| Data | SQLite (local), Postgres (cloud), local or S3-compatible file storage |
| Hosting | Vercel (frontend), Render free tier (API), Hugging Face ZeroGPU Spaces (GPU) |
| Quality | pytest (335 tests, offline), ruff, ESLint, GitHub Actions |

---

## Getting started

### Prerequisites

Python 3.11+ and Node 20+. No GPU, Docker or model downloads are needed: the tagger ships in
the repo and every GPU feature falls back to a local engine.

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# optional: put free API keys (see Configuration) in a .env file at the repo root
uvicorn automix.main:app --reload --app-dir src     # http://localhost:8000/docs
```

### Frontend

```bash
cd frontend
npm install
echo "VITE_API_BASE_URL=http://localhost:8000" > .env.local
npm run dev                                         # http://localhost:5173
```

Without keys the app still runs. Analysis, mixing, voice-to-beat and the studio engines work
fully offline, and the music and voice features use deterministic mock providers.

---

## Configuration

Settings are environment variables, read by [`settings.py`](backend/src/automix/settings.py)
(prefix `AUTOMIX_`). All keys are free-tier.

| Variable | Enables |
| --- | --- |
| `GROQ_API_KEY` | Lyrics, prompt expansion, Prompt Guard, Whisper consent check |
| `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | LLM failover |
| `HF_TOKEN` | Free ZeroGPU Spaces: music, style transfer, separation, voice conversion |
| `RAPIDAPI_KEY` | Song recognition (Shazam, 2,500 requests / month free) |
| `AUTOMIX_FULL_SONG_PROVIDER` | `jiosaavn` fetches full-length song audio for covers (unofficial source, for testing; default `none`) |
| `AUTOMIX_DATABASE_URL` | Postgres instead of SQLite (e.g. Neon free tier) |
| `AUTOMIX_CORS_ORIGINS` | Allowed frontend origins |
| `AUTOMIX_TAGGER_MODEL` | `mn10_as` (default), `mn04_as` (5× smaller), or `none` |
| `FAL_KEY`, `REPLICATE_API_TOKEN`, `SEEDVC_URL` | Optional paid or self-hosted fallbacks |

---

## API overview

Interactive docs: [`/docs`](https://automix-api.onrender.com/docs). Errors always have the shape
`{"detail": str, "code": str}`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness plus a capability map of which features are enabled |
| `POST` / `GET` | `/v1/files` | Upload / list audio |
| `POST` | `/v1/analysis` | Analyse a track (cached) |
| `POST` | `/v1/lyrics` | Generate lyrics |
| `POST` | `/v1/jobs` | Start a job: `generate`, `song`, `mix`, `voice_to_beat`, `style_transfer`, `remix`, `cover`, `voice_song` |
| `GET` | `/v1/jobs/{id}` | Poll job status, progress and result |
| `POST` | `/recognize` | Identify a song from a clip |
| `GET` | `/v1/songs/search` | Worldwide song search |
| `POST` | `/v1/songs/preview`, `/v1/songs/full` | Add a result's 30 s preview, or its full track, to the library |
| `POST` / `GET` / `DELETE` | `/v1/voices[/{id}]` | Voice profiles |
| `POST` | `/v1/voices/{id}/challenge`, `/consent`, `/samples` | Consent and enrolment |
| `GET` | `/v1/voices/{id}/insights` | Agent learning curve, best preset, suggestions |
| `POST` | `/v1/renders/{id}/feedback` | Rate a render (the agent's reward signal) |
| `GET` | `/v1/metrics/ai` | LLM latency, tokens and errors (token-protected) |

---

## Testing and CI

```bash
cd backend
pytest -q            # 335 tests, fully offline: HTTP is mocked, providers are fakes
ruff check src tests
cd ../frontend && npm run lint && npm run build
```

- Tests run without network access or API keys. Remote services are mocked with
  `httpx.MockTransport`, and DSP is checked against synthetic signals with known answers (a
  click track at 124 BPM, a chord progression, a sung melody).
- The tagger tests check the numpy front end and the ONNX outputs against torch reference values.
- [CI](.github/workflows/ci.yml) runs lint, tests and the frontend build on every push. Separate
  workflows export the tagger to ONNX and deploy the optional Modal app.

---

## Deployment

| Component | Host | How |
| --- | --- | --- |
| Frontend | Vercel | Auto-deploys `main`; root directory `frontend` |
| API | Render free web service | Auto-deploys `main` from [`render.yaml`](render.yaml); secrets are set in the dashboard |
| GPU models | Hugging Face ZeroGPU Spaces | Called over the Gradio REST API using `HF_TOKEN` |
| Head training | Kaggle | `kaggle kernels push -p infra/kaggle/<kernel>` |

Free-tier limits: the API sleeps after 15 minutes idle (the first request then takes 30–60 s),
its disk is ephemeral (set `AUTOMIX_DATABASE_URL` to persist data), and ZeroGPU has a daily
quota, after which features use their on-server fallbacks.

---

## Repository layout

```
frontend/                React app (pages/, pages/shared/, landing/)
backend/
  src/automix/
    api/                 routers, middleware, rate limiting, error handlers
    ai/                  LLM gateway, providers, guardrails, Prompt Guard, metrics
    analysis/            rhythm, tonal, ONNX tagger, trained heads, models/
    mixing/              DJ planner, renderer, EQ / crossover / WSOLA DSP
    beat/                voice-to-beat: transcription, arrangement, synths, MIDI
    restyle/             style transfer, remix, studio DSP, GPU Space clients
    music/               generation providers, router, prompt builder
    voice/               consent, quality gate, reference builder, conversion, agent, studio
    container.py         composition root
  tests/                 335 offline tests
infra/
  kaggle/                training pipeline (features → heads)
  models/                EfficientAT → ONNX export
  modal/                 optional self-hosted Seed-VC app
docs/                    architecture, feature specs (F01–F12), ADRs, standards
```

---

## Licences and attribution

- **ACE-Step** 1.5 (MIT code; weights licence being confirmed) and v1 (Apache-2.0), **EfficientAT** (MIT), **Seed-VC** (GPL-3.0, used as a remote
  service and not distributed here). Llama Prompt Guard 2 and Whisper are used through Groq.
- **Datasets:** FMA (Defferrard et al., ISMIR 2017; commercial-licence tracks only), OpenMIC-2018
  (Humphrey, Durand and McFee, ISMIR 2018; CC BY 4.0), AudioSet labels (Google, CC BY 4.0). The
  AudioSet ontology is CC BY-SA 4.0.
- Song search uses the public iTunes and Deezer APIs. The optional full-song import uses JioSaavn's
  unofficial web API: it is off by default, meant for testing, and must stay off for a public or
  commercial launch. Recognition
  uses the Shazam API on RapidAPI.
- Full licence review: [docs/04](docs/04-tech-stack-and-licensing.md).

The previous codebase is archived under the git tag `legacy-v0`.
