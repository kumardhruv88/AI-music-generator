# 03 — Target Architecture

## 1. Design principles

1. **Thin API, heavy workers.** The public API never runs ML in its own process. It validates requests, stores files, creates jobs and returns results. All audio processing runs in workers. As a result the API fits on any free 512 MB host, and the heavy work scales to zero when idle.
2. **One audio core library, many entry points.** All DSP and ML code lives in one Python package (`automix_core`) with no web or framework imports. The API, the workers, the CLI and the tests import the same code.
3. **Provider-agnostic adapters.** Every external dependency sits behind an interface: the music model, LLM, storage, recognition fallback and job executor. A provider closing its API (as MiniMax did) means swapping one adapter, not rewriting the product.
4. **Same code locally and in production.** `docker compose up` runs Postgres and MinIO (S3-compatible) locally. Production uses Neon and Cloudflare R2 with the same code paths.
5. **Commercial-safe by default.** Only MIT, Apache-2.0, BSD or ISC dependencies ship in production. Anything else needs a written decision (see [04](04-tech-stack-and-licensing.md)).

## 2. System diagram

```mermaid
flowchart LR
    subgraph Client
      FE[React SPA on Vercel<br/>pages unchanged<br/>api.js = adapter]
    end

    subgraph API["API service (FastAPI, CPU-light)"]
      R[REST routers<br/>/upload /analyze /mix<br/>/generate-ai /recognize /jobs]
      JOBS[Job service]
    end

    subgraph Data
      PG[(Postgres - Neon<br/>tracks, jobs, analyses,<br/>fingerprints, usage)]
      S3[(Object storage - Cloudflare R2<br/>uploads, outputs)]
    end

    subgraph Workers["Workers (Modal, scale-to-zero)"]
      CPU[CPU functions<br/>analysis, mixing,<br/>fingerprinting, stems*]
      GPU[GPU functions L4<br/>ACE-Step 1.5 generation,<br/>cover/remix, stems]
    end

    EXT[External fallbacks<br/>AudD recognition<br/>Groq/Gemini LLM]

    FE -->|HTTPS JSON / multipart| R
    R --> JOBS
    JOBS -->|spawn| CPU
    JOBS -->|spawn| GPU
    R <--> PG
    R -->|presigned URLs| S3
    CPU <--> S3
    GPU <--> S3
    CPU --> PG
    GPU --> PG
    R --> EXT
```

`*` Demucs stem separation can run on CPU but takes minutes, so in production it runs on GPU.

## 3. Request lifecycle

**Short tasks (≤ 3 s; synchronous):** upload metadata, job status, lyrics generation (an LLM call), and the recognition lookup.

**Long tasks (asynchronous jobs):** analysis (10–30 s), mixing (20–60 s), generation (15–90 s including cold start), voice-to-beat, style transfer and remix.

```
POST /v1/jobs {type, params}   → 202 {job_id, status:"queued"}
GET  /v1/jobs/{job_id}          → {status: queued|running|succeeded|failed, progress, result, error}
```

The frontend pages expect one awaited call per action, for example `await api.mixTracks(...)` returning the final result. **`api.js` hides the job protocol.** Each method submits a job, polls `GET /v1/jobs/{id}` every 1.5 s, and resolves with the exact legacy response shape. The pages never notice the difference. See [05-api-contract.md](05-api-contract.md).

The API also keeps **compatibility endpoints** (`POST /upload`, `/analyze`, `/mix`, `/generate-ai`, `/recognize`, `GET /output/{id}`) that wait for the job internally, with a 120 s timeout. These help with curl testing and protect any old client.

## 4. Repository layout (target)

```
/frontend                 React app (unchanged, except src/api.js and one URL constant)
/backend
  pyproject.toml          uv workspace; Python 3.11
  /packages
    /automix_core         pure audio library (no web, no cloud SDKs)
      io.py               decode (ffmpeg), resample, loudness, encode
      analysis/           beats.py, key.py, tagging.py, energy.py, vocals.py
      mixing/             planner.py, stretch.py, transitions.py, mastering.py
      fingerprint/        peaks.py, hashing.py, matcher.py
      generation/         prompt_builder.py, providers/ (acestep_local, acestep_modal, fal)
      symbolic/           hum_to_midi.py, drum_patterns.py
    /automix_api          FastAPI app
      main.py, settings.py, deps.py
      routers/            upload, analyze, mix, generate, recognize, lyrics, jobs, health, compat
      schemas/            pydantic v2 request/response models
      services/           storage.py (S3), jobs.py, executor.py (local|modal), llm.py, recognition.py
      db/                 SQLAlchemy 2 models + Alembic migrations
    /automix_workers
      modal_app.py        Modal app: images, volumes, @function definitions
      tasks/              analyze.py, mix.py, generate.py, stems.py, fingerprint_ingest.py
  /tests                  unit (core), API (httpx TestClient), golden-audio regression
  /scripts                catalogue ingestion CLI, model download, eval scripts
/infra
  docker-compose.yml      postgres, minio, api (local dev)
  Dockerfile.api
/docs                     this folder
/.github/workflows        ci.yml, deploy-api.yml, deploy-workers.yml
```

## 5. Data model (Postgres)

| Table | Key columns | Notes |
|---|---|---|
| `files` | `id` (uuid hex), `kind` (upload/output), `s3_key`, `filename`, `mime`, `duration_s`, `sample_rate`, `sha256`, `owner_id`, `created_at`, `expires_at` | `sha256` deduplicates uploads and caches analysis |
| `analyses` | `file_id` → files, `version`, `result` JSONB, `created_at` | Keyed by (sha256, analyzer version) |
| `jobs` | `id`, `type`, `status`, `params` JSONB, `result` JSONB, `error`, `progress`, `executor_call_id`, timestamps, `owner_id` | Single source of truth for async work |
| `songs` | `id`, `title`, `artist`, `album`, `isrc`, `cover_url`, `source`, `licence`, `fingerprinted_at` | Recognition catalogue |
| `fingerprints` | `hash` BIGINT, `song_id` INT, `offset` INT | About 16 bytes/row plus index; B-tree index on `hash` |
| `usage_events` | `owner_id`, `event`, `units`, `created_at` | Quotas, dashboard statistics, cost tracking |
| `users` (Phase 4) | from the auth provider | Anonymous `owner_id` (signed cookie or header) until then |

## 6. Executor abstraction

```python
class Executor(Protocol):
    def submit(self, job_type: str, job_id: str, params: dict) -> str: ...   # returns call id
```
- `LocalExecutor`: runs tasks in a process pool on the developer's machine, with the GPU if one is present.
- `ModalExecutor`: `modal.Function.from_name("automix", f).spawn(job_id, params)`.

Workers write `status`, `progress` and `result` straight to Postgres, and outputs straight to R2. **No Redis or Celery is needed.** Postgres is the queue state, and Modal is the scheduler. Add a queue only if we leave Modal.

## 7. Security baseline

- CORS allows only the Vercel production and preview domains and `localhost:5173`.
- Uploads: 50 MB and 15 min maximum, validated with `ffprobe` (never trust the extension), and stored under random keys. Downloads use presigned URLs that expire after 1 h.
- Rate limits per `owner_id` and IP, for example 30 analyses/h and 10 generations/day on the free tier.
- Secrets live only in platform secret stores (Modal secrets, the hosting provider's environment, GitHub Actions secrets). `.env` is for local use only and is gitignored.
- Lifecycle rule: anonymous uploads and outputs are deleted after 7 days.
