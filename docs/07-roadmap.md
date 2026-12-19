# 07 — Delivery Roadmap (step by step)

**Planning assumptions:**
- Team: 2 engineers (1 backend/ML, 1 full-stack) plus a founder acting as product owner.
- Sprints are 1 week long.
- Estimates are in ideal dev-days with a 25% buffer built into the phase dates.
- If the team is one person, double the calendar time. The order of work stays the same.

```
Week:   1    2    3    4    5    6    7    8    9   10   11   12   13   14
P0  ████                                                             Foundations
P1       ███████████████                                             Platform + Upload + Analysis      → M1
P2                      ██████████████                               Mix v2 + Recognition              → M2
P3                                    ███████████████████            Generation, Lyrics, V2B, Style, Remix → M3
P4                                                       ██████████  Hardening + Beta launch           → M4
```

## Phase 0: Foundations (week 1)

| # | Step | Output | Owner | Status |
|---|---|---|---|---|
| 0.1 | Audit the inherited repo and notebooks | [01](01-current-state-audit.md), [02](02-notebooks-review.md) | Eng | ✅ |
| 0.2 | Architecture, stack, API contract and hosting docs | [03](03-target-architecture.md)–[06](06-infrastructure-and-hosting.md) | Eng | ✅ |
| 0.3 | Tag `legacy-v0`; delete dead code, the scraper and third-party URLs | [08](08-repo-cleanup-log.md) | Eng | ✅ |
| 0.4 | Create accounts: Modal, Neon, Cloudflare R2, Render, Sentry, Groq, AudD (trial). Store all credentials in a password manager. | Credentials vault | Founder | ☐ |
| 0.5 | Licence actions: open an issue or email ACE-Step about the weights licence (L1); confirm the GPL position (L2) | Written answers in `docs/adr/` | Founder | ☐ |
| 0.6 | Branch protection on `main` (PR + green CI required), PR template, CODEOWNERS | GitHub settings | Eng | ☐ |
| 0.7 | Check Vercel Root Directory = `frontend`, and add the `VITE_API_BASE_URL` variable (see [06 §2a](06-infrastructure-and-hosting.md)) | Vercel settings | Founder | ☐ |

**Gate G0:** all accounts exist; the docs are reviewed and signed off by the founder.

## Phase 1: Platform, Upload and Analysis (weeks 2–4) → milestone M1

| # | Step | Detail | Days |
|---|---|---|---|
| 1.1 | Backend skeleton | uv workspace, `automix_core` / `automix_api` / `automix_workers`, ruff, mypy, pytest, pre-commit | 1 |
| 1.2 | Local infra | `infra/docker-compose.yml` with Postgres 16 and MinIO; `.env.example`; `make dev` | 0.5 |
| 1.3 | CI | `ci.yml`: lint, type-check, tests, frontend build | 0.5 |
| 1.4 | Settings, logging, errors | pydantic-settings, structured JSON logs, the `{detail, code}` error handler, Sentry | 1 |
| 1.5 | DB and migrations | SQLAlchemy models `files`, `jobs`, `analyses`; Alembic | 1 |
| 1.6 | Storage service | S3 client for R2/MinIO, presigned URLs | 0.5 |
| 1.7 | **F01 Upload** | [F01](features/F01-upload-and-library.md) | 3 |
| 1.8 | Job system | `/v1/jobs`, `LocalExecutor`, `ModalExecutor`, progress updates | 2 |
| 1.9 | **F02 Analysis** | [F02](features/F02-audio-analysis.md), including the eval harness | 8 |
| 1.10 | Compatibility routes and the full `api.js` adapter | [05 §3](05-api-contract.md) | 1.5 |
| 1.11 | Deploy staging | Render, Modal `staging`, Neon branch, R2 staging bucket; Vercel preview pointed at staging | 1 |

**M1 demo:** on the Vercel preview, upload a track and see real BPM, key, genre, mood and instruments. **Exit criteria:** F01 and F02 acceptance tests are green; CI is green; staging is up.

## Phase 2: DJ Mix v2 and Recognition (weeks 5–7) → milestone M2

| # | Step | Days |
|---|---|---|
| 2.1 | F02 structure / sections (needed by the mix planner) | 2 |
| 2.2 | **F03 Mix engine v2**: planner, renderer, mastering, verification | 10 |
| 2.3 | Listening test, v1 vs v2 | 1 |
| 2.4 | **F05 Recognition**: fingerprint engine, Postgres index, ingestion CLI, AudD fallback | 7 |
| 2.5 | Seed the catalogue (CC-BY plus our own tracks) and run the accuracy harness | 2 |
| 2.6 | **First production deploy of the API.** Set `VITE_API_BASE_URL` in Vercel Production, then merge to `main`. This is the first time the live site uses our backend. | 1 |

**M2 demo:** a beat-matched, phrase-aligned mix of two songs, and Shazam identifying both a catalogue song and a mainstream song (via AudD). **Exit criteria:** F03 and F05 targets are met, and production runs fully on our own infrastructure.

## Phase 3: Generative features (weeks 8–11) → milestone M3

| # | Step | Days |
|---|---|---|
| 3.1 | ACE-Step spike, local and on Modal; benchmark; ADR addendum | 2 |
| 3.2 | **F04 Generation**: provider interface, Modal GPU function, safety, quotas | 8 |
| 3.3 | **F08 Lyrics**: LLM adapter and page wiring | 4 |
| 3.4 | Stems service (shared) | 2 |
| 3.5 | **F07 Style transfer**, including the rename of artist-named styles | 5 |
| 3.6 | **F09 Remix** | 7 |
| 3.7 | **F06 Voice-to-beat** | 7 |
| 3.8 | Page wiring for the 4 mocked pages (approved frontend exception) | 3 |

**M3 demo:** all 10 pages are backed by real features. **Exit criteria:** every feature acceptance test passes; the average quality panel score is ≥ 3.5.

## Phase 4: Hardening and beta launch (weeks 12–14) → milestone M4

| # | Step |
|---|---|
| 4.1 | Auth (Supabase Auth or Clerk), login UI, `owner_id` everywhere, persistent track library ([N7](14-new-features-and-improvements.md)) |
| 4.2 | Quotas, rate limits, usage metering, `/v1/stats` for the dashboard |
| 4.3 | Load test (k6): 50 concurrent users; check autoscaling and cold-start behaviour |
| 4.4 | Security review: OWASP API Top 10, dependency audit (`pip-audit`, `npm audit`), secrets scan |
| 4.5 | Observability: Sentry alerts, uptime checks, Modal cost alerts, AudD budget alert |
| 4.6 | Legal: ToS, privacy policy, content policy, licence register sign-off (L1–L6) |
| 4.7 | Upgrade to paid plans (Render always-on, Vercel Pro); domain; status page |
| 4.8 | Closed beta with 50–200 users; feedback loop; bug bash |

**M4 = public beta.**

## Phase 5: Post-launch backlog
See [14-new-features-and-improvements.md](14-new-features-and-improvements.md):
- Auto-DJ sets
- stems download
- a LoRA "house sound" fine-tune on licensed data
- continuous recognition
- collaborative projects
- mobile PWA

## Ways of working
- **Branching:** trunk-based. Short-lived `feat/<feature-id>-<slug>` branches, PRs under 400 lines, squash-free merges to keep history, Conventional Commits.
- **Definition of Done:** code, tests and docs updated; CI green; deployed to staging; acceptance criteria demoed; no new Sentry errors for 24 h.
- **Rituals:** Monday planning (30 min), daily async stand-up, Friday demo plus retro (45 min), and a phase gate review with the founder at each milestone.
- **Tracking:** GitHub Projects board with columns Backlog → Ready → In progress → Review → Done. Each feature doc's build steps become issues labelled `F0x`.
