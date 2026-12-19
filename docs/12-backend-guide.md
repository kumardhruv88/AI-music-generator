# 12 — Backend Developer Guide

How the backend in `/backend` is built, run and extended. The architecture is in [03](03-target-architecture.md) and the contract in [05](05-api-contract.md).

## 1. Packages and dependency rules

```
automix_api      ──▶ automix_core
automix_workers  ──▶ automix_core
automix_api      ──▶ automix_workers (only the task *names* and param schemas, never the heavy imports)
automix_core     ──▶ (numpy, scipy, librosa, torch, model libs) — NO web/db/cloud imports
```
An `import-linter` contract in CI enforces these rules.

| Package | Contains | Heavy deps? |
|---|---|---|
| `automix_core` | Algorithms: `io`, `analysis`, `mixing`, `fingerprint`, `generation`, `symbolic` | Yes (torch, librosa, model wrappers), installed as **extras** (`automix_core[analysis]`, `[generation]`) |
| `automix_api` | FastAPI app, routers, schemas, DB, storage, executors, LLM and AudD clients | No. The API image stays under about 250 MB so it fits 512 MB hosts |
| `automix_workers` | Modal app, task functions, images and volumes | Pulls in core extras |

## 2. Local development

```bash
# prerequisites: Python 3.11, uv, Docker Desktop, ffmpeg on PATH, Node 20+
cp .env.example .env                       # local secrets (gitignored)
docker compose -f infra/docker-compose.yml up -d    # postgres:16 + minio
cd backend && uv sync --all-extras
uv run alembic upgrade head
uv run uvicorn automix_api.main:app --reload --port 8000
# frontend
cd frontend && cp .env.example .env.local && npm install && npm run dev   # http://localhost:5173
```
`AUTOMIX_EXECUTOR=local` runs jobs in a process pool on your machine. Set `AUTOMIX_EXECUTOR=modal` plus `MODAL_ENVIRONMENT=staging` to send jobs to Modal from your laptop, for example to try generation without a local GPU.

## 3. Configuration (`automix_api/settings.py`)
| Variable | Example | Notes |
|---|---|---|
| `AUTOMIX_ENV` | `local` / `staging` / `production` | |
| `AUTOMIX_DATABASE_URL` | `postgresql+psycopg://…` | Neon pooled URL in the cloud |
| `AUTOMIX_S3_ENDPOINT`, `AUTOMIX_S3_BUCKET`, `AUTOMIX_S3_KEY`, `AUTOMIX_S3_SECRET` | R2 / MinIO | |
| `AUTOMIX_EXECUTOR` | `local` / `modal` | |
| `AUTOMIX_CORS_ORIGINS` | `https://ai-music-generator-blond.vercel.app,http://localhost:5173` | Plus a regex for Vercel previews |
| `AUTOMIX_MUSIC_PROVIDER` | `acestep_modal` / `acestep_local` / `fal` | F04 |
| `AUTOMIX_LLM_PROVIDERS` | `groq,gemini,ollama` | Tried in order (F08) |
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `AUDD_API_TOKEN`, `FAL_KEY`, `HF_TOKEN`, `SENTRY_DSN` | secrets | Kept in platform secret stores |
| `AUTOMIX_MAX_UPLOAD_MB`, `AUTOMIX_MAX_DURATION_S`, `AUTOMIX_RETENTION_DAYS` | 50, 900, 7 | |

## 4. Anatomy of a job (how to add a new feature)
1. **Core function** in `automix_core`: pure, typed, tested, and takes a `progress: Callable[[float, str], None]`.
   ```python
   def render_mix(a: Audio, b: Audio, plan: MixPlan, progress: ProgressFn) -> Audio: ...
   ```
2. **Params and result schemas** in `automix_api/schemas/jobs.py` (Pydantic): `MixParams`, `MixResult`.
3. **Task** in `automix_workers/tasks/mix.py`:
   ```python
   def run(job_id: str, params: dict, ctx: TaskContext) -> dict:
       p = MixParams.model_validate(params)
       a, b = ctx.load_audio(p.file_id_a), ctx.load_audio(p.file_id_b)
       ...
       out_id = ctx.save_audio(mix, kind="output")
       return MixResult(output_file_id=out_id, ...).model_dump()
   ```
   `TaskContext` hides storage, DB progress updates and logging. The same task runs under `LocalExecutor` and Modal.
4. **Modal binding** in `modal_app.py`: choose an image, `cpu` / `memory` / `gpu`, `timeout`, volumes and secrets.
5. **Register** the job type in `JOB_REGISTRY` (`type → task, params schema, executor profile, quota cost`).
6. **Tests:**
   - core unit tests;
   - a task test using `LocalExecutor` and MinIO;
   - a contract test for the result shape.
7. **Docs:** update the feature doc and `05-api-contract.md`.

## 5. Job state machine
```
queued ──spawn──▶ running ──success──▶ succeeded
   │                 │
   └──(cancel)       └──error/timeout──▶ failed (retryable? → queued, max 2 retries)
```
- Workers update `progress` and `stage` at most every 500 ms.
- A **reaper** (a cron every 5 min) marks `running` jobs older than their timeout as `failed`, with code `TIMEOUT`.
- Idempotency: `POST /v1/jobs` accepts an `Idempotency-Key` header. Analyze jobs are deduplicated by `(sha256, analyzer_version)`.

## 6. Error codes
| HTTP | `code` | When |
|---|---|---|
| 400 | `INVALID_PARAMS` | Schema validation failed |
| 404 | `FILE_NOT_FOUND` / `JOB_NOT_FOUND` | Unknown id or not owned by the caller |
| 413 | `TOO_LARGE` | Upload over the limit |
| 415 | `UNSUPPORTED_MEDIA` | ffprobe found no audio stream |
| 422 | `TOO_LONG` / `TEMPO_INCOMPATIBLE` / `ARTIST_IMPERSONATION` / `CONTENT_BLOCKED` | Domain rule violated |
| 429 | `RATE_LIMITED` / `QUOTA_EXCEEDED` | |
| 502 | `PROVIDER_ERROR` | All providers failed (generation, LLM, AudD) |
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
