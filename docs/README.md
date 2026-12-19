# AutoMixAI: Engineering Documentation

AutoMixAI is an AI music platform: audio analysis, an automatic DJ mixer, AI music and song generation, song recognition, voice-to-beat, style transfer, AI lyrics and remixing. The React frontend is live on Vercel. The backend is being **rebuilt from scratch** on our own infrastructure, using only free or commercially licensed tools.

## Executive summary
- **Where we are:** the inherited backend was broken and depended on other people's Hugging Face Spaces. Its "trained models" were never committed, and 4 of the 10 pages are UI mock-ups. See [01](01-current-state-audit.md).
- **What we're building:**
  - a thin FastAPI service;
  - Modal workers for CPU and GPU work (scale to zero);
  - Neon Postgres and Cloudflare R2.
  
  The models are:
  - ACE-Step 1.5 for generation (MIT);
  - Beat This! (MIT) for beats;
  - CLAP (Apache-2.0) and AST (BSD-3) for tagging;
  - our own fingerprint engine plus AudD for recognition;
  - Groq or Gemini, falling back to self-hosted Qwen, for lyrics.
- **Cost:** $0 during development; about $40–50/mo in closed beta; about $300–400/mo at 10× beta scale. See [04 §4](04-tech-stack-and-licensing.md).
- **Timeline:** 14 weeks to public beta with 2 engineers, in 5 phases with demoable milestones. See [07](07-roadmap.md).
- **Blocking decisions:** confirm the ACE-Step weights licence (L1); recognition catalogue policy (L3); rename the artist-named styles (L4). See [04 §5](04-tech-stack-and-licensing.md).

## Reading order
| # | Document | For |
|---|---|---|
| 01 | [Current state audit](01-current-state-audit.md) | Everyone |
| 02 | [Notebooks review](02-notebooks-review.md) | ML |
| 03 | [Target architecture](03-target-architecture.md) | Engineers |
| 04 | [Tech stack, licences and costs](04-tech-stack-and-licensing.md) | Founders, engineers |
| 05 | [API contract](05-api-contract.md) | Frontend + backend |
| 06 | [Infrastructure and hosting](06-infrastructure-and-hosting.md) | DevOps |
| 07 | [Master build plan (all features, step by step)](07-roadmap.md) | Everyone |
| 08 | [Repo cleanup log](08-repo-cleanup-log.md) | Engineers |
| 09 | [Engineering standards](09-engineering-standards.md) | Engineers |
| 10 | [Risk register](10-risk-register.md) | Founders |
| 11 | [Design system](11-design-system.md) | Frontend / design |
| 12 | [Backend developer guide](12-backend-guide.md) | Backend |
| 13 | [ML and audio logic](13-ml-and-audio-logic.md) | ML / audio |
| 14 | [New features and improvements](14-new-features-and-improvements.md) | Product |
| 15 | [AI engineering: gateway, guardrails, latency, cost](15-ai-engineering.md) | AI / backend |
| 16 | [Voice Studio research and build plan (F10–F12)](16-voice-studio-build-plan.md) | Everyone |

## Feature plans
| ID | Feature | Page | Phase |
|---|---|---|---|
| [F01](features/F01-upload-and-library.md) | Upload and track library | Uploads | 1 |
| [F02](features/F02-audio-analysis.md) | AI audio analysis | AI Analysis | 1 |
| [F03](features/F03-dj-mix-engine.md) | DJ mix engine v2 | Mix Engine | 2 |
| [F04](features/F04-ai-music-generation.md) | AI music generation | Beat Gen | 3 |
| [F05](features/F05-song-recognition.md) | Song recognition | Shazam AI | 2 |
| [F06](features/F06-voice-to-beat.md) | Voice-to-beat | Voice-To-Beat | 3 |
| [F07](features/F07-style-transfer.md) | Style transfer | Style Transfer | 3 |
| [F08](features/F08-ai-lyrics.md) | AI lyrics | AI Lyrics | 3 |
| [F09](features/F09-remix-engine.md) | Remix engine | Remix Engine | 3 |
| [F10](features/F10-ai-cover-studio.md) | AI Cover Studio (any song in your voice) | Cover Studio (new) | C |
| [F11](features/F11-sing-my-song.md) | Sing My Song (AI song in your voice) | Sing My Song (new) | C |
| [F12](features/F12-self-improving-voice-agent.md) | Self-improving voice agent | My Voice (new) | C |

## Architecture decisions
[ADR-001](adr/ADR-001-rebuild-backend-from-scratch.md) Rebuild from scratch ·
[ADR-002](adr/ADR-002-modal-for-compute.md) Modal compute ·
[ADR-003](adr/ADR-003-ace-step-for-generation.md) ACE-Step 1.5 ·
[ADR-004](adr/ADR-004-postgres-job-state-no-redis.md) Postgres job state ·
[ADR-005](adr/ADR-005-hybrid-recognition.md) Hybrid recognition ·
[ADR-006](adr/ADR-006-r2-object-storage.md) R2 storage

> Facts about third-party pricing, free tiers and licences were checked on 2026-12-19 and are marked (V) verified or (U) unverified in the documents. Re-check them at each phase gate.
