# AutoMixAI

AI music platform: analyse tracks, auto-mix them like a DJ, generate music and full songs from text, recognise songs, turn a hum into a beat, restyle and remix, and write lyrics.

> **Status: rebuilding.** The frontend is live on Vercel. The backend is being rebuilt from scratch. Start with the plan in [`docs/`](docs/README.md).

## Repository layout
```
frontend/   React 19 + Vite single-page app (deployed on Vercel, root directory = frontend)
docs/       architecture, feature plans, roadmap, standards, ADRs
backend/    (Phase 1) FastAPI API + audio core + Modal workers
infra/      (Phase 1) docker-compose for local Postgres + MinIO
```

## Run the frontend
```bash
cd frontend
cp .env.example .env.local     # set VITE_API_BASE_URL
npm install
npm run dev                    # http://localhost:5173
```

## Tech stack
React, Vite and WaveSurfer on Vercel · FastAPI and Pydantic on Render · Modal (CPU + GPU workers) · Neon Postgres · Cloudflare R2 · ACE-Step 1.5, Beat This!, CLAP, AST, Demucs, basic-pitch. Details and licences: [docs/04](docs/04-tech-stack-and-licensing.md).

## Contributing
Conventional Commits, small PRs, green CI, and docs updated with code. See [docs/09](docs/09-engineering-standards.md).

The previous codebase is archived under the git tag `legacy-v0`.
