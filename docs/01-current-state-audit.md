# 01 — Current State Audit (as of 2026-12-19)

> Audit of the inherited repository. The conclusion: **rebuild the backend from scratch; keep the frontend; keep only ideas from the old code.**

## 1. What the repository contains

| Area | Path | What it is | Status |
|---|---|---|---|
| Frontend | `frontend/` | React 19 + Vite 7 SPA, 11 pages, deployed on Vercel | **Works (UI).** Keep. Out of scope for changes except the API adapter (see §5). |
| Deployed backend | `hf_backend/app.py` | One 1,400-line FastAPI file: upload, analyze, mix, procedural beats, MiniMax proxy, RapidAPI Shazam | **Broken in working copy.** Committed version works but depends on third parties. Reference only. |
| Local backend | `backend/` | Modular FastAPI app (routes / services / schemas) | Runs, but every ML path falls back to heuristics because no `.h5` model was ever committed. Reference only. |
| Duplicate model code | `models/`, `src/` | Heuristic classifier classes | **Dead.** Imported by nothing. |
| Fingerprinting | `dejavu/` | Vendored copy of the open-source Dejavu (MIT) + a YouTube scraper | The engine behind the working "Shazam" page, but running on a friend's HF Space we don't control. |
| Training | `notebooks/kaggle/` (6), `scripts/` (2), `backend/app/data/` | Kaggle training notebooks and dataset downloaders | **Not reusable** — see [02-notebooks-review.md](02-notebooks-review.md). |
| CI | `.github/workflows/daily_scrape.yml` | Daily cron: download songs from YouTube, fingerprint, push DB to HF Space | Uses the friend's secrets; legal risk. Disable. |

## 2. Feature-by-feature reality check

| Frontend page | What the user sees | What actually happens today | Verdict |
|---|---|---|---|
| Upload | Upload audio files | Calls a broken Gradio Space (`aryan012234/ai_music_gen`) via `@gradio/client` | **Broken** |
| AI Analysis | BPM, beats, genre, mood, instruments, tags, vocals, energy | Backend broken. When it worked: librosa BPM + two 3rd-party HF genre/mood models (GTZAN-trained, licence unclear); instruments/tags never implemented | **Broken / partial** |
| Mix Engine | Auto DJ mix of two tracks | Backend broken. When it worked: decent DSP (LUFS, time-stretch, bass-swap crossfade) but naive structure (mixes the *end* of track A into the *start* of B, averages BPMs, no key awareness, no phrase alignment) | **Broken; algorithm needs redesign** |
| Beat Gen | Prompt → AI beat (+ lyrics) | Proxied to the `MiniMaxAI/MiniMax-Music3` HF Space. MiniMax closed its music API to new users (Aug 2026). The other "/generate" was a 5-sound numpy drum synth. | **Broken** |
| Shazam AI | Record 10 s → song identified | Posts to friend's Space `bharatverse11-song-detection` (Dejavu + SQLite DB of YouTube-scraped songs) | **Works, but not ours**, legal risk, limited catalogue |
| Voice-to-Beat | Hum → beat | `setTimeout` mock; recording is never sent anywhere | **Fake** |
| Style Transfer | Apply "producer style" | `setTimeout` mock; styles named after real artists (Metro Boomin, Kanye, Daft Punk, Zimmer) | **Fake + legal risk** |
| AI Lyrics | Genre/mood/subject → lyrics | `setTimeout` mock picking 1 of 3 canned texts | **Fake** |
| Remix Engine | Re-genre a track | `setTimeout` mock | **Fake** |
| Dashboard / Hero | Stats, landing | Static; "Mixes created / AI generations" hard-coded to 0 | UI only |

## 3. Critical defects found

1. `hf_backend/app.py` (uncommitted) has its `FastAPI()` app and all schemas deleted → `IndentationError` at import. Leftover debug code calls `demo.launch()` mid-file (blocks), and Gradio handlers call `generate_musicgen_hf()` / `shazam_recognize()` which don't exist. Produced by the throwaway codemods `hf_backend/refactor.py`, `refactor2.py`.
2. `frontend/src/api.js` (uncommitted) is bound to that broken Gradio Space; `getOutputUrl()` returns the id instead of a URL.
3. `.gitignore` ignores **all** `*.txt` and `*.md` → `requirements.txt` and Space README were never committed; a fresh clone cannot build anything.
4. No trained model weights exist anywhere; README claims (78% genre accuracy, "StableBeaT LoRA trained on 40,000 segments") are **not backed by any artefact in the repo**.
5. All backend URLs are hard-coded to other people's HF accounts (`bharatverse11-*`, `aryan012234/*`).

## 4. Keep / Rebuild / Delete

| Item | Decision | Reason |
|---|---|---|
| `frontend/` | **Keep** | Product UI is good. |
| `frontend/src/api.js` | **Rewrite (adapter only)** | It is the integration seam; pages stay untouched. |
| `hf_backend/` mixing DSP ideas (LUFS, EQ bass-swap crossfade) | **Keep as reference** | Re-implemented properly in `F03`. |
| `backend/app/services/beat_generator.py` genre/pattern tables | **Keep as reference** | Useful defaults for BPM ranges per genre. |
| `dejavu/` algorithm | **Keep as reference** | Re-implemented as our own recognition service on Postgres (see `F05`). |
| `models/`, `src/`, `backend/app/model`, `backend/app/data`, `*.pkl`, `refactor*.py`, `app_gradio.py`, `scraper_progress.json`, root `vercel.json` | **Delete** | Dead, duplicate or broken. |
| `notebooks/`, `scripts/` | **Archive** (git tag `legacy-v0`, then delete from `main`) | Non-commercial datasets, leaky methodology. |
| `.github/workflows/daily_scrape.yml` | **Delete** | Downloads copyrighted music from YouTube; uses someone else's secrets. |
| `README.md` | **Rewrite** | Current claims are inaccurate. |

The full step-by-step cleanup is in [08-repo-cleanup-plan.md](08-repo-cleanup-plan.md).

## 5. Constraint: "don't touch the frontend"

Every page calls the backend through `frontend/src/api.js` (except `ShazamPage.jsx`, which hard-codes its URL). The plan therefore:

- keeps **every page component unchanged** for Phase 1–2;
- rewrites **only `api.js`** (same method names, same arguments, same return shapes), reading the backend URL from `VITE_API_BASE_URL`;
- changes **one constant** in `ShazamPage.jsx` (`BACKEND_URL`) — unavoidable, because it points to a server we don't own;
- the four mocked pages (Voice-to-Beat, Style Transfer, Lyrics, Remix) contain `setTimeout` mocks with no API hook. Wiring them **requires small page edits** in Phase 3 — this is an explicit, approved exception to be signed off by the product owner (see [07-roadmap.md](07-roadmap.md)).
