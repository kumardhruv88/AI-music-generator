# 09 — Engineering Standards (quality, testing, CI/CD, security, observability)

## 1. Code standards
| Area | Rule |
|---|---|
| Python | 3.11; `uv` for dependencies (`uv.lock` committed); `ruff` lint and format (line length 100); `mypy --strict` on `automix_core` and `automix_api` |
| Structure | `automix_core` must not import FastAPI, SQLAlchemy, boto3 or Modal (enforced with an import-linter contract). All I/O goes through injected interfaces. |
| Types | Pydantic v2 models at every boundary (API, job params, job results); dataclasses inside core |
| Audio conventions | `float32` numpy arrays shaped `(channels, samples)`; sample rate always passed explicitly; never rely on library default sample rates |
| Determinism | Every random process takes a `seed`; seeds are stored in job results |
| Config | `pydantic-settings` with the `AUTOMIX_` prefix; no `os.environ` lookups scattered through the code |
| JS | Existing ESLint config; new code is small focused modules; no new UI framework |
| Commits | Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`, `refactor:`, `perf:`, `ci:`), one logical change per commit |

## 2. Testing pyramid
| Level | Tool | What | When |
|---|---|---|---|
| Unit | pytest | Core DSP/ML functions on synthetic signals (click tracks, sine chords, noise) | Every PR, < 60 s |
| Golden audio | pytest + fixtures (CC0/CC-BY, under 5 MB total in `backend/tests/fixtures/audio`) | Analysis numbers, mix alignment, fingerprint matches; tolerances, not exact equality | Every PR |
| API / contract | pytest + httpx `TestClient`, plus a schema snapshot of `openapi.json` | Response fields the frontend reads ([05](05-api-contract.md)) | Every PR |
| Integration | docker-compose (Postgres + MinIO) in CI | Upload → job → result end to end with `LocalExecutor` | Every PR to `main` |
| Model evaluation | `scripts/eval_*.py` | Accuracy reports (BPM, key, genre, recognition) as CI artefacts | Nightly and on model changes |
| E2E smoke | Playwright (Phase 4) | Upload → analyse → mix on staging | After each deploy |
| Load | k6 | 50 concurrent users, mixed workload | Before beta |
| Human panel | Listening tests | Mix and generation quality | Each phase gate |

The coverage target is ≥ 85% on `automix_core` and ≥ 75% overall. Don't chase 100% coverage on Modal glue code.

## 3. CI/CD (GitHub Actions)
- `ci.yml` (PR + `main`): ruff → mypy → pytest (unit, contract, integration) → `npm ci && npm run lint && npm run build` in `frontend/`.
- `deploy-api.yml` (`main`): build and push the image, trigger the Render deploy hook, run `alembic upgrade head`, smoke test.
- `deploy-workers.yml` (`main`, changes under `backend/packages/automix_workers` or `automix_core`): `modal deploy --env main`.
- `nightly.yml`: model evaluation reports plus a dependency audit.
- Required checks on `main`: `ci`. Merging requires 1 approval (or self-review with a checklist while the team is one person).

## 4. Security
- **Secrets:** only in Render, Modal and GitHub secret stores. `.env` files are local and gitignored. Run `gitleaks` in CI.
- **Uploads:** validated by content (`ffprobe`), size and duration limits, random object keys, no user-controlled paths, ffmpeg run with timeouts and no network (`-nostdin`, protocol whitelist `file,pipe`).
- **AuthZ:** every file and job query is filtered by `owner_id`. Never return another owner's presigned URL.
- **Abuse:** per-owner and per-IP rate limits (slowapi or Redis-free token buckets in Postgres); daily generation quotas; the AudD budget guard.
- **CORS:** explicit origins only (production domain, Vercel preview regex, localhost).
- **Dependencies:** `pip-audit`, `npm audit`, Dependabot weekly.
- **Content safety:** prompt and lyric filters (no real-artist impersonation, no illegal content); generated audio carries a metadata tag.
- **Privacy:** recordings sent to `/v1/recognize` are processed in memory and **never stored**. Uploads expire after 7 days for anonymous users. A GDPR-style deletion endpoint follows in Phase 4.

## 5. Observability
| Signal | Tool | Alert |
|---|---|---|
| Errors | Sentry (API + workers) | New issue → email/Discord |
| Uptime | UptimeRobot `/health` every 5 min | 2 consecutive failures |
| Job health | `jobs` table: failure rate, p95 duration per type | Failure rate > 5% over 1 h |
| Cost | Modal usage dashboard + budget; AudD spend counter | 80% of the monthly budget |
| Logs | Structured JSON with `request_id` and `job_id` propagated into workers | — |

## 6. Documentation rules
- Every architecture decision gets an ADR in `docs/adr/` (context → decision → consequences).
- Every feature PR updates its feature doc's *Status* line and, if needed, [05-api-contract.md](05-api-contract.md).
- The README stays short and points to `docs/`.
