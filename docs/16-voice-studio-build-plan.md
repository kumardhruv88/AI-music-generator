# 16 — Voice Studio: Research and Build Plan

**Features:**
- **F10 AI Cover Studio:** any song, sung in your voice.
- **F11 Sing My Song:** our AI song, sung in your voice.
- **F12 Self-improving voice agent:** the shared engine behind both.

Status: in progress (Dec 2026). Owner: AI engineering. Feature plans: [F10](features/F10-ai-cover-studio.md), [F11](features/F11-sing-my-song.md), [F12](features/F12-self-improving-voice-agent.md). Decision record: [ADR-007](adr/ADR-007-voice-conversion-engine.md).

## 1. What the user gets

| Feature | User flow | Output length |
|---|---|---|
| **F10 AI Cover Studio** | Search a song (any country, via Deezer/iTunes) → upload the song file → pick your voice → choose the section and customise (key, vocal/music balance, fades) → listen, rate, download | Up to 5 min (full song) |
| **F11 Sing My Song** | Describe a song → we write lyrics and compose the music (F08 + F04) → it's sung in your voice → listen, rate, download | 15–60 s (short by design) |
| **F12 Voice agent** | Record your voice once (with consent) → every render is scored, you rate it, and the agent tunes itself per voice; add more takes to improve it | — |

## 2. Research: how others build this

| Project | Stars (approx., Dec 2026) | What we take from it | What we do differently |
|---|---|---|---|
| [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc) | ~28k | The standard SVC pipeline: content encoder + F0 + vocoder; per-voice training | It needs hours of training per voice and a local GPU. We use zero-shot instead |
| [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) / Applio | very high | Separate → convert → remix. `index_rate`, `protect` and pitch shift as user knobs | RVC needs a trained model per voice (~10 min data, GPU time). Seed-VC beats RVC v2 on speaker similarity (0.74 SECS) |
| [AICoverGen](https://github.com/SociallyIneptWeeb/AICoverGen) | well-known | **The reference architecture for covers.** Pipeline: get audio → separate vocals (MDX) → de-reverb → convert → mix with instrumental, plus gain, pitch and reverb controls | Not multi-user, no consent flow and no feedback loop. It downloads from YouTube; we use user upload (decision of 2026-12-19) |
| [Ultimate RVC](https://github.com/JackismyShephard/ultimate-rvc) | AICoverGen successor | **Intermediate-result caching.** Separating a song once and reusing the stems for every voice is the biggest cost saver | We cache stems by audio hash in our own storage |
| [Seed-VC](https://github.com/Plachtaa/seed-vc) | ~3.9k (archived Nov 2025, GPL-3.0) | **Zero-shot singing voice conversion** from a 1–30 s reference. The f0-conditioned 44.1 kHz model, 30–50 diffusion steps. Fine-tuning works from small data (100 steps ≈ 2 min on a T4) | It's archived, so we pin a commit and host it ourselves on Modal (no hosted API is reliably available; Replicate's `azer/seed-vc` page is gone) |
| [SoulX-Singer](https://arxiv.org/abs/2602.07803) | ~1.1k (Apache-2.0) | Zero-shot **singing synthesis** from lyrics plus melody, trained on 42k h | Candidate v2 for F11: sing lyrics directly in the user's voice, with no conversion step |
| [Amphion SVC](https://huggingface.co/spaces/amphion/singing_voice_conversion) | HF Space | Key-shift UX, demo design | It only converts to fixed singers |
| SECS metric (YourTTS, ECAPA/Resemblyzer papers) | — | **Speaker-similarity score** = cosine of speaker embeddings. Report it with the encoder named. ~0.6 separates same from different speakers | Our automatic quality signal for the agent (F12) |
| ElevenLabs voice-captcha pattern | industry | Proves a live person consents: they read a random phrase aloud, and the voice must match | We use Groq Whisper for the phrase check (free) |

**Engine decision ([ADR-007](adr/ADR-007-voice-conversion-engine.md)):** **Seed-VC zero-shot**, self-hosted on Modal. A new voice works instantly (no training queue), quality beats RVC v2, and the free credit covers testing. Fine-tuning per user is the "graduation" path in F12.

## 3. Architecture

```
            ┌──────────── F10 cover ────────────┐   ┌──────── F11 my song ────────┐
 upload ───►│ trim → separate (cached) ─┐        │   │ lyrics (F08) → ACE-Step (F04)│
            └───────────────────────────┼────────┘   └──────────────┬──────────────┘
                                        ▼                           ▼ separate
                         ┌──────── Voice agent (F12) ────────┐
                         │ choose params (bandit, per voice) │
 voice profile ─────────►│ convert vocals (Seed-VC on Modal) │──► mix (gains, fades,
 (consented samples,     │ score: SECS + pitch sanity        │      loudness) ──► file
  curated reference)     │ below threshold? retry new params │
                         └──────────────▲────────────────────┘
                                        │ user rating (1–5 + tags)
                                        └── reward → policy update
```

Providers follow the existing pattern (provider protocol + router + mock), so each step can be swapped:

| Step | Primary | Fallback | Local dev |
|---|---|---|---|
| Song search | Deezer API (keyless) | iTunes Search API (keyless) | recorded fixtures |
| Separation | fal.ai `fal-ai/demucs` (`htdemucs`, $0.0007/s) | Modal (same Demucs image) | mock (band-split) |
| Voice conversion | Modal Seed-VC endpoint (ours) | — | mock (pitch-shifted copy) |
| Consent phrase ASR | Groq `whisper-large-v3-turbo` | — | scripted |
| Similarity score | returned by the Modal endpoint (speaker encoder in the same GPU container) | — | mock score |
| Mixing, trim, fades, loudness | local numpy (light) | — | same |

## 4. Build plan (ordered, each line is one or more small commits)

### Phase V1: Voice foundations (backend, fully testable offline)
| # | Step | Done when |
|---|---|---|
| V1.1 | `POST /v1/files` upload (audio types, size/duration limits, decoded with soundfile) | Upload tests pass; `file_id` returned |
| V1.2 | DB models: `voice_profiles`, `voice_samples`, `renders`, `render_feedback` | Tables are created; model tests pass |
| V1.3 | Audio quality analyser: duration, clipping, loudness, silence ratio, SNR estimate → pass/warn/fail with reasons | Unit tests on synthetic signals |
| V1.4 | Reference builder: picks the cleanest voiced segments from all samples → ≤ 25 s reference clip | Unit tests |
| V1.5 | Consent challenge: random phrase → user reads it → Whisper transcript → fuzzy match ≥ 0.8 → consent stored with timestamp and phrase | Tests with scripted ASR; live check on Groq |
| V1.6 | Voice API: create profile, add sample, verify consent, get profile (quality, reference, stats) | API tests |

### Phase V2: Song search
| # | Step | Done when |
|---|---|---|
| V2.1 | `SongSearch` providers (Deezer → iTunes failover), normalised results (title, artist, album, cover, duration, preview URL, source IDs), TTL cache | Tests with recorded responses |
| V2.2 | `GET /v1/songs/search?q=` with rate limit | API test; live check: "Hum Tere Bin" |

### Phase V3: Engines
| # | Step | Done when |
|---|---|---|
| V3.1 | Provider-reachable file URLs (public URL in the cloud, data URI locally) | Tests |
| V3.2 | Separation provider: fal Demucs + mock + **stem cache by audio hash** | Tests with MockTransport |
| V3.3 | Voice conversion provider: Modal Seed-VC client + mock | Tests |
| V3.4 | Mixer: trim, align, vocal/music gain, fades, peak-safe loudness, WAV/MP3 out | Unit tests |
| V3.5 | Modal app `infra/modal/seed_vc_app.py` (Seed-VC + speaker encoder) + GitHub Action deploy | Deploys from CI once the `MODAL_TOKEN_*` secrets are set |

### Phase V4: Pipelines
| # | Step | Done when |
|---|---|---|
| V4.1 | `cover` job (F10): load → trim → separate (cached) → agent convert → mix → save; stems returned | E2E test on mocks |
| V4.2 | `voice_song` job (F11): `song` pipeline → separate → agent convert → mix | E2E test on mocks |

### Phase V5: Self-improving voice agent
| # | Step | Done when |
|---|---|---|
| V5.1 | Parameter policy: Thompson-sampling bandit over preset arms (diffusion steps, CFG rate, auto-key), with per-voice posteriors stored in the DB and a global prior | Unit tests prove convergence on a simulated user |
| V5.2 | Evaluate-and-retry: SECS below threshold → one retry with the next-best arm (bounded cost) | Tests |
| V5.3 | `POST /v1/renders/{id}/feedback` (1–5 + tags) → reward = rating blended with SECS → posterior update | API tests |
| V5.4 | Reference curation: track which reference version wins in ratings; prompt the user to add takes when quality is low | Tests |
| V5.5 | `GET /v1/voices/{id}/insights`: quality trend, best settings, suggestions | API test |
| V5.6 | (Later) Fine-tune graduation: ≥ 3 min of clean samples → Seed-VC fine-tune on Modal → A/B against zero-shot through ratings | Modal job |

### Phase V6: Frontend (new pages, matching the design system)
| # | Step |
|---|---|
| V6.1 | **My Voice** page: record/upload, live quality meter, consent phrase, samples list, insights |
| V6.2 | **AI Cover Studio** page: search bar with results (cover art, preview), upload the song, voice picker, section selection (waveform), knobs (key, vocal/music balance, fades), progress, player, A/B with the original, rating |
| V6.3 | **Sing My Song** page: prompt, genre/mood, duration 15–60 s, lyrics preview, player, rating |
| V6.4 | Navigation entries, API client functions |

### Phase V7: Hardening
- Limits: per-IP job quotas for conversion. Uploads ≤ 50 MB and ≤ 10 min; references ≤ 25 s.
- Abuse:
  - Voice profiles are bound to the uploader (`client_id` now, `owner_id` after auth).
  - Consent is required before any conversion.
  - Every output carries an audio watermark (later: AudioSeal).
- Docs: update F10–F12 with measured latency and cost. Run a listening test (MOS + SECS).

## 5. Rest of the product (order after Voice Studio)

The full table is in [07-roadmap.md](07-roadmap.md). In order:
1. Storage on R2 (generated audio survives restarts).
2. Deploy staging (Render + Modal + Neon).
3. F02 analysis (light, hosted where heavy).
4. F05 recognition.
5. F03 mix v2.
6. F07 style transfer, F09 remix and F06 voice-to-beat. These reuse the separation + generation engines built here.
7. Auth + quotas.
8. Beta.

## 6. Costs (test scale, list prices)

| Item | Unit cost | 100 covers of 4 min |
|---|---|---|
| Separation (fal Demucs) | $0.0007/s | ~$17, **~$0 after the stem cache when the same song is reused** |
| Seed-VC on Modal (L4/T4) | ~$0.0002/s GPU | ~$1–3 |
| Whisper consent check (Groq) | free tier | $0 |
| Song search | keyless | $0 |
