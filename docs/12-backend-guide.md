# 12 — Backend Developer Guide

How the backend in `/backend` is built, run and extended. The architecture is in [03](03-target-architecture.md) and the contract in [05](05-api-contract.md).

## 1. Layout (as built)

The original plan split the backend into three packages, with Docker and local GPU models. The founders' laptops have no GPU, no Docker and limited RAM, so the backend is now **one light package**. Every heavy model runs on hosted servers.

```
backend/src/automix/
  main.py            app factory: CORS, middleware, error handlers, routers, lifespan
  container.py       composition root: builds every service once from settings
  settings.py        pydantic-settings (env vars + repo-root .env + backend/.env)
  errors.py          AppError hierarchy -> {"detail", "code"} responses
  db.py, models.py   SQLAlchemy 2 (SQLite/WAL locally, Postgres in the cloud): jobs, files
  storage.py         blob store (local disk; R2 later) + file records
  jobs.py            DB-persisted job queue on a thread pool, with progress reporting
  api/               rate limiter, request-id middleware, error envelope, routes/
  ai/                LLM gateway, providers, guardrails, Prompt Guard, breakers, metrics
  lyrics/            prompts, parsing/validation, LyricsService
  music/             prompt builder, ACE-Step providers (fal, Replicate, self-hosted, mock),
                     failover router, MusicService (generate + full song pipelines)
```
Dependency rule: `api` → services → `ai`. Services never import FastAPI, so they're testable without HTTP. See [15-ai-engineering.md](15-ai-engineering.md) for the AI layer.

## 2. Local development (no Docker, no GPU)

```bash
# prerequisites: Python 3.11+, Node 20+. Nothing heavy is installed locally.
cd backend
pip install -e ".[dev]"                     # skip if the packages are already installed globally
# keys go in the repo-root .env or backend/.env (both gitignored); see backend/.env.example
python -m uvicorn automix.main:app --reload --app-dir src --port 8000   # http://localhost:8000/docs
python -m pytest                            # offline: no network, no keys
python -m ruff check src tests
# frontend
cd frontend && cp .env.example .env.local && npm install && npm run dev   # http://localhost:5173
```
With no music key set, `AUTOMIX_ENV=local` uses the **mock** provider: a small numpy synth, so the whole flow works offline. With `GROQ_API_KEY` set, lyrics, prompt enhancement and Prompt Guard all use Groq's free tier.

## 3. Configuration (`automix/settings.py`)
`backend/.env.example` lists every key. The most important ones:

| Variable | Default | Notes |
|---|---|---|
| `AUTOMIX_ENV` | `local` | `local`/`test` enable the mock music provider |
| `AUTOMIX_DATABASE_URL` | `sqlite:///./data/automix.db` | Neon pooled URL in the cloud |
| `AUTOMIX_PUBLIC_BASE_URL` | `http://localhost:8000` | Used to build absolute `output_url`s |
| `AUTOMIX_CORS_ORIGINS` / `AUTOMIX_CORS_ORIGIN_REGEX` | localhost + the Vercel app / `*.vercel.app` | |
| `AUTOMIX_LLM_PROVIDERS` | `groq,gemini,openrouter,ollama` | Tried in order; providers without keys are skipped |
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | — | Free tiers |
| `AUTOMIX_GROQ_MODEL` / `AUTOMIX_GROQ_FAST_MODEL` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | `reasoning_effort=low` |
| `AUTOMIX_MUSIC_PROVIDERS` | `fal,replicate,acestep` | ACE-Step 1.5 on hosted GPUs |
| `FAL_KEY`, `REPLICATE_API_TOKEN`, `AUTOMIX_ACESTEP_BASE_URL` | — | |
| `AUTOMIX_PROMPT_GUARD_ENABLED` / `_THRESHOLD` / `_FAIL_CLOSED` | `true` / `0.8` / `false` | Needs `GROQ_API_KEY` |
| `AUTOMIX_RATE_LIMIT_LYRICS_PER_HOUR` / `_GENERATE_PER_HOUR` | 60 / 20 | Per client IP |
| `AUTOMIX_TRUSTED_PROXY_HOPS` | 0 | Set to 1 on Render |
| `AUTOMIX_METRICS_TOKEN` | — | Protects `/v1/metrics/ai` |

## 4. Adding a job type
1. Define **params and result** Pydantic models (e.g. `music/schemas.py`).
2. Write a **service method** `(params, ctx: JobContext) -> result` that calls `ctx.progress(fraction, stage)` as it goes. Raise `AppError` subclasses for user-facing failures.
3. **Register** it in `container.py`: `jobs.register("mix", MixParams, lambda p, ctx: mixer.mix(p, ctx))`.
4. If it spends paid compute, add it to `_GPU_JOBS` in `api/routes/jobs.py` so it shares the generation rate limit.
5. **Tests:** service tests with fake providers, plus an API test that submits the job and polls it (`tests/test_api.py` shows the pattern).
6. **Docs:** update the feature doc and `05-api-contract.md`.

## 5. Job state machine
```
queued ──spawn──▶ running ──success──▶ succeeded
   │                 │
   └──(cancel)       └──error/timeout──▶ failed (retryable? → queued, max 2 retries)
```
- Workers update `progress` and `stage` at most every 500 ms.
- On startup, `JobService.recover_interrupted()` marks jobs left `queued`/`running` by a previous process as `failed` with code `INTERRUPTED` (built).
- *Planned:* a **reaper** (a cron every 5 min) marks `running` jobs older than their timeout as `failed`, with code `TIMEOUT`.
- *Planned:* idempotency. `POST /v1/jobs` accepts an `Idempotency-Key` header. Analyze jobs are deduplicated by `(sha256, analyzer_version)`.

## 6. Error codes
| HTTP | `code` | When |
|---|---|---|
| 400 | `INVALID_PARAMS` | Schema validation failed |
| 404 | `FILE_NOT_FOUND` / `JOB_NOT_FOUND` | Unknown id or not owned by the caller |
| 413 | `TOO_LARGE` | Upload over the limit |
| 415 | `UNSUPPORTED_MEDIA` | ffprobe found no audio stream |
| 400 | `INPUT_TOO_LONG` | Prompt exceeds the LLM input budget |
| 422 | `TOO_LONG` / `TEMPO_INCOMPATIBLE` / `ARTIST_IMPERSONATION` / `CONTENT_BLOCKED` | Domain rule violated |
| 422 | `PROMPT_INJECTION` | Blocked by guardrail layer 1 or Prompt Guard |
| 503 | `PROVIDER_NOT_CONFIGURED` / `INTERRUPTED` / `GUARD_UNAVAILABLE` | Missing keys / server restarted mid-job / guard down in fail-closed mode |
| 504 | `TIMEOUT` | Legacy `/generate-ai` waited too long; poll the returned job instead |
| 429 | `RATE_LIMITED` / `QUOTA_EXCEEDED` | |
| 502 | `PROVIDER_ERROR` / `OUTPUT_REJECTED` | All providers failed / model output failed validation |
| 500 | `INTERNAL` | Bug. Reported to Sentry with the `request_id` |

## 7. Database conventions
- UUIDv4 hex ids (32 characters, compatible with the frontend's `file_id.slice(0, 8)`).
- `created_at` and `updated_at` timestamps in UTC; JSONB for results; no ORM lazy loading in request handlers.
- Every schema change is an Alembic migration, reviewed in its PR and backward compatible for one deploy (expand → migrate → contract).

## 8. Performance budgets
| Endpoint / job | Budget (p95, warm) |
|---|---|
| `POST /v1/files` (10 MB) | 3 s |
| `GET /v1/jobs/{id}` | 100 ms |
| `POST /v1/recognize` | 1.5 s (catalogue hit) / 4 s (AudD) |
| `analyze` (4-min track) | 25 s |
| `mix` (2 × 5 min) | 60 s |
| `generate` (30 s audio) | 45 s |
