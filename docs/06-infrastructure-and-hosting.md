# 06 — Infrastructure and Hosting (alternatives to Hugging Face)

## 1. Why not Hugging Face Spaces

| Fact (checked 2026-12-19) | Impact |
|---|---|
| Creating new **Docker or Gradio Spaces now requires HF PRO ($9/mo)**. Free accounts can host only 2 ZeroGPU Gradio Spaces. | The old setup cannot be recreated for free. |
| ZeroGPU gives free users a few GPU-minutes per day, and requests queue behind other users. | Not viable for a product |
| CPU Basic Spaces sleep after 48 h idle and have non-persistent disk. | Uploaded files and the SQLite DB are lost on restart. |
| Gradio-client APIs are an implementation detail, not a stable REST contract. | This is what broke the frontend. |

**Keep Hugging Face for model hosting only.** Download weights from the Hub, and optionally publish our own fine-tuned weights to a private model repo, which is free. Don't serve the product from it.

## 2. Recommended production topology

| Component | Service | Free tier (V = verified) | Upgrade path |
|---|---|---|---|
| Frontend | **Vercel** | Hobby, free (non-commercial use) | Pro $20/mo at company launch |
| API (FastAPI, no ML) | **Render** web service | Free: 512 MB, sleeps after 15 min idle, about 1 min cold start (V) | Starter about $7/mo (always on). Alternatives: Railway ($5 credit, V), Fly.io ($5/mo with card, V), Google Cloud Run (generous free tier, U) |
| Heavy compute | **Modal** | $30/mo credit; T4 $0.000150/s, L4 $0.000206/s (V) | Pay as you go; Modal startup credits programme |
| Database | **Neon Postgres** | 1 GB per project, never pauses, scales to zero (V) | Launch plan |
| Files | **Cloudflare R2** | 10 GB-month, free egress (V) | $0.015/GB-mo (U) |
| Errors | **Sentry** Developer | 5K errors/mo (V) | Team plan |
| Uptime | UptimeRobot or Better Stack | Free monitors | — |
| Secrets | Render env, Modal secrets, GitHub Actions secrets | Free | Doppler or Infisical later |
| Domain + DNS + TLS | Cloudflare | Free DNS (domain about $10/yr) | — |

**Cold start mitigation (free tier):** a GitHub Actions cron or an UptimeRobot monitor pings `/health` every 10 min during demo hours. This avoids the 1-minute Render wake-up. Remove it once the API is on the paid always-on plan.

### Zero-cost alternative for an always-on CPU box (optional)
**Oracle Cloud Always Free** Ampere A1 VM (historically 4 OCPU / 24 GB RAM / 200 GB disk, **U**; capacity is often unavailable in popular regions). If we get one, it can run the API, Postgres and the CPU workers in Docker Compose at $0 with no cold starts. Treat it as an opportunistic bonus, not as the plan of record.

## 2a. Existing Vercel deployment (owner's account): rules

The frontend is **already live on Vercel** at `ai-music-generator-blond.vercel.app` and builds from `main`. To avoid breaking it:

1. **Root directory:** the Vercel project must use **Root Directory = `frontend`**, which uses `frontend/vercel.json`. The duplicate root `vercel.json` was removed. Check this in *Vercel → Project → Settings → Build & Deployment* before merging.
2. **Environment variable:** set `VITE_API_BASE_URL` under *Settings → Environment Variables*, for both *Production* and *Preview*. It must point at our deployed API (staging URL for Preview, production URL for Production). Vite bakes it in at build time, so a redeploy is needed after changing it.
3. **Merge order:** don't merge `rebuild/foundation` into `main` until the API is deployed and `VITE_API_BASE_URL` is set. Otherwise production falls back to `http://localhost:8000` and every backend feature, including song recognition, stops working on the live site.
4. **Previews:** every pushed branch gets a Vercel preview URL automatically. Use those for QA, and add the `*.vercel.app` preview domain to the API's CORS allow-list (regex).
5. **Plan:** Vercel Hobby is for non-commercial use. Upgrade the team to Pro (decision L6) before the company launch.

## 3. Environments

| Env | Frontend | API | Workers | Data |
|---|---|---|---|---|
| `local` | `npm run dev` (5173) | `uv run uvicorn` (8000) | `LocalExecutor` (in-process; uses the local GPU if present) | Docker: Postgres 16, MinIO |
| `staging` | Vercel preview deployments | Render service `automix-api-staging` | Modal env `staging` | Neon branch `staging`, R2 bucket `automix-staging` |
| `production` | Vercel production | Render `automix-api` | Modal env `main` | Neon `main`, R2 `automix-prod` |

Neon **branches** give staging a copy-on-write copy of production data at no cost.

## 4. Developer laptop requirements

| Task | Needs |
|---|---|
| API, analysis, mixing, recognition | Any laptop with 8 GB+ RAM, Python 3.11, Docker Desktop, FFmpeg |
| ACE-Step generation locally | NVIDIA GPU with **≥ 6 GB VRAM** (turbo, INT8, CPU offload; vendor claims under 4 GB is possible). Without one, use the Modal `staging` environment from the laptop (`modal run`), which stays within the free credit. |
| Demucs stems | GPU preferred. CPU works but takes about 1–3 min per song. |
| Experiments / training | Kaggle notebooks (about 30 GPU-h/week, U), Colab (dev only; serving is prohibited, V) |

## 5. Deployment pipeline

```
PR opened  → CI: ruff + mypy + pytest (unit + API + contract) + frontend lint/build
           → Vercel preview + (optional) Render preview
merge main → deploy-api.yml: build Docker image → Render deploy hook → alembic upgrade head
           → deploy-workers.yml: `modal deploy backend/packages/automix_workers/modal_app.py --env main`
           → smoke test: /health, upload fixture, analyze fixture (staging first, then prod)
tag vX.Y.Z → release notes, changelog
```

## 6. Model weights management
- Weights download at **image build time** into a Modal Volume (`automix-models`) and are never committed to git.
- `scripts/models.lock.yaml` pins each model's HF repo, revision (commit SHA), SHA256 and licence.
- Licence review happens whenever a pinned revision changes.
