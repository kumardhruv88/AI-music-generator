# 04 — Tech Stack, Licences and Costs

Research date: 2026-12-19. **(V)** = checked on the official source page. **(U)** = unverified; confirm it before relying on it. Licence readings are engineering guidance, not legal advice. The founders must sign off on the items in §5.

## 1. Platform stack

| Layer | Choice | Why | Licence / cost |
|---|---|---|---|
| Frontend | React 19 + Vite on **Vercel** (existing) | Already built and deployed | Free (Hobby). Vercel Hobby is non-commercial; move to Pro ($20/mo) at company launch (U). |
| API | **Python 3.11, FastAPI, Pydantic v2, Uvicorn** | Async, typed, auto OpenAPI docs | MIT, free |
| Packaging | **uv** (workspace), **ruff** (lint and format), **mypy**, **pytest** | Fast, reproducible lockfile | Free |
| DB | **Postgres on Neon** + SQLAlchemy 2 + Alembic | Free tier doesn't pause; 1 GB per project (V) | Free, then $19/mo (U) |
| Object storage | **Cloudflare R2** (S3 API); MinIO locally | 10 GB free, **no egress fees** (V) | Free, then $0.015/GB-mo (U) |
| Workers (CPU + GPU) | **Modal** | $30/mo free credit; per-second billing; scale to zero; L4 at $0.000206/s (V) | Free credit, then usage-based |
| API hosting | **Render** free web service to start; Railway, Fly or Koyeb as alternatives | See [06](06-infrastructure-and-hosting.md) | Free (sleeps), then about $7/mo (U) |
| Errors and monitoring | **Sentry** Developer (5K errors/mo) (V); Better Stack or UptimeRobot free uptime checks | — | Free |
| CI/CD | **GitHub Actions** | Free for public repos; about 2,000 min/mo private (V) | Free |
| Auth (Phase 4) | **Supabase Auth** or **Clerk** free tier | Needs a frontend login UI (later phase) | Free tier |

## 2. Audio and ML stack, per capability

| Capability | Primary tool | Licence | Commercial? | Fallback |
|---|---|---|---|---|
| Decode / encode | **FFmpeg** (subprocess) | LGPL/GPL build; used as an external binary | Yes (we don't distribute it) | — |
| Audio I/O | soundfile, numpy, scipy | BSD | Yes | — |
| Beats, downbeats, BPM | **Beat This!** (CPJKU) | MIT, code **and weights** (V) | Yes | librosa `beat_track` (ISC) |
| Key + Camelot | **librosa CQT chroma + Krumhansl–Schmuckler / Temperley profiles** (own code) | ISC | Yes | ACE-Step audio understanding (U) |
| Genre, mood, tags | **LAION CLAP `larger_clap_music`** zero-shot | Apache-2.0 (V) | Yes | `dima806/music_genres_classification` (Apache-2.0, weak) |
| Instruments, vocals | **AST AudioSet** (`MIT/ast-finetuned-audioset-10-10-0.4593`) | BSD-3 (V) | Yes | Demucs vocal-stem energy |
| Loudness (LUFS) | **pyloudnorm** | MIT (V) | Yes | — |
| Time-stretch / pitch-shift | **Rubber Band via `pedalboard`** (Spotify) | GPLv3 (V) | Server-side SaaS only; **needs legal sign-off** | librosa phase vocoder (ISC), audiotsm WSOLA (MIT) |
| Filters, limiter, EQ | scipy.signal (own code); pedalboard if approved | BSD / GPLv3 | Yes / see above | — |
| Stem separation | **python-audio-separator** running **htdemucs** | MIT code (V); Demucs weights licence not stated (U) | Probably yes | Original `demucs` (archived 2025-01-01; fork `adefossez/demucs`) |
| Music generation | **ACE-Step 1.5** (2B turbo, plus the 0.6B/1.7B LM planner) | MIT code (V); weights tagged MIT, but the repo has no LICENSE file (U) | **Yes, once the weights licence is confirmed in writing** | **HeartMuLa-oss-3B** (Apache-2.0, V); hosted fal.ai ACE-Step 1.5 (about $0.0003 per audio-second, U) |
| Short loops / one-shots | Stable Audio Open Small | Stability Community Licence: free under $1M annual revenue (V) | Yes, below the threshold | — |
| Hum → MIDI | **basic-pitch** (Spotify) | Apache-2.0 (V) | Yes | torchcrepe (MIT) for pitch only |
| Song recognition (own catalogue) | **Own implementation of the Dejavu algorithm** on Postgres (based on dejavu, MIT) | MIT | Yes | audfprint (MIT) |
| Song recognition (global catalogue) | **AudD API** | Commercial | Paid: free trial of 300 requests over 14 days; $5/mo per 1,000 requests (V) | ACRCloud (paid; price not public) |
| Lyrics LLM | **Groq** `openai/gpt-oss-120b` (quality) / `gpt-oss-20b` (fast) through the LLM gateway | Apache-2.0 open weights; provider ToS | Yes | Gemini Flash free tier → OpenRouter `:free` → **Ollama + Qwen3** self-hosted |
| Prompt-injection classifier | **Llama Prompt Guard 2 (86M)** on Groq | Llama 4 Community Licence (V) | Yes, under 700M MAU | Pattern rules only (layer 1 always runs) |

## 3. Explicitly rejected (do not ship)

| Tool / dataset | Reason |
|---|---|
| MiniMax Music API / HF Space | Closed to new users (Aug 2026). The old integration was a scraping-style Gradio client. |
| MusicGen / AudioCraft weights, YuE / YuE2, MERT, MAEST | Weights are CC BY-NC (non-commercial) (V) |
| Essentia library and Essentia models | AGPLv3 / CC BY-NC-SA. Possible only with a purchased licence (V) |
| madmom pretrained models | CC BY-NC-SA (V) |
| AcoustID web service | Free only for non-commercial use (V) |
| ACE Music V1 Flash | Its licence forbids music-generation apps without a separate agreement (U) |
| Suno / Udio "unofficial APIs" | Breach their ToS; accounts get banned; litigation risk |
| GTZAN, Ballroom, MedleyDB, MagnaTagATune, GiantSteps audio, scraped lyrics | Research or non-commercial datasets |
| `yt-dlp` scraping of YouTube for the recognition catalogue | Breaches YouTube's ToS and copyright. See [10-risk-register.md](10-risk-register.md) |
| Hugging Face Spaces as the production backend | New Docker/Gradio Spaces need PRO ($9/mo); free CPU Spaces sleep; ZeroGPU quotas are tiny (V) |

## 4. Monthly cost model

| Stage | Assumptions | Estimated monthly cost |
|---|---|---|
| Development (now → M2) | Team testing; under 200 generations/mo | **$0.** Everything fits the free tiers (Modal $30 credit) |
| Closed beta (M3–M4) | 200 users, 3,000 analyses, 1,500 mixes, 2,000 generations of 30–60 s, 3,000 recognitions | Modal: about 2,000 × 25 s on L4 ≈ 14 GPU-h ≈ $10, plus CPU jobs ≈ $10 → **covered by the $30 credit**. AudD: about $15. Render paid instance $7. Vercel Pro $20. **≈ $40–50/mo** |
| Public launch | 10× beta | Modal about $200, AudD $50–150, Neon $19, Render $25, R2 about $5 → **≈ $300–400/mo**. Apply to the Modal startup credits programme (V) before launch. |

All prices are list prices at the research date and change often. Re-check them at each phase gate.

## 5. Decisions requiring founder or legal sign-off (blocking)

| # | Decision | Recommendation | Needed by |
|---|---|---|---|
| L1 | Confirm the **ACE-Step 1.5 weights licence** (repo issue or email to the authors) | Proceed with development now; block public launch until confirmed. HeartMuLa (Apache-2.0) is the contingency. | Phase 3 gate |
| L2 | Use Rubber Band (GPL) server-side via pedalboard | Accept for SaaS, because we don't distribute it. Keep the librosa fallback behind a flag. | Phase 2 |
| L3 | Recognition catalogue source (no scraping) | Own and partner catalogue plus the AudD fallback | Phase 2 |
| L4 | Rename "producer styles" that use real artist names (Metro Boomin, Kanye West, Daft Punk, Hans Zimmer) | Use generic style names (for example "Dark Atlanta Trap", "Orchestral Epic") | Phase 3 |
| L5 | Ownership of generated audio and user uploads in the Terms of Service | Write the ToS and privacy policy before the public beta | Phase 4 |
| L6 | Vercel Hobby → Pro for commercial use | Upgrade at the company launch | Phase 4 |
