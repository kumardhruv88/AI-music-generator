# 08 — Repository Cleanup Log

The work happened on branch `rebuild/foundation`. The complete inherited codebase is preserved in the annotated git tag **`legacy-v0`**:

```bash
git show legacy-v0 --stat           # what was there
git checkout legacy-v0 -- dejavu/   # restore any folder for reference
git push origin legacy-v0           # publish the tag (one-time, recommended)
```

The owner's uncommitted work-in-progress (the half-finished Gradio migration of `hf_backend/app.py` and `frontend/src/api.js`, plus `app_gradio.py`, `refactor.py` and `refactor2.py`) was saved with `git stash`, not deleted:

```bash
git stash list                      # "pre-rebuild WIP: gradio migration …"
git stash show -p stash@{0}         # inspect
```

## Removed

| Removed | Why | Reference kept in |
|---|---|---|
| `models/`, `src/` | Dead duplicate heuristic classifiers; imported by nothing | — |
| `notebooks/kaggle/*` (6 notebooks + 3 READMEs), `scripts/` | Non-commercial datasets, leaky splits, no measured results | [02](02-notebooks-review.md) |
| `backend/` (old FastAPI app + `.pkl` scalers) | Model weights were never committed; every path fell back to heuristics | [F02](features/F02-audio-analysis.md) |
| `hf_backend/` | Depended on the MiniMax Space and RapidAPI; broken working copy | [F03](features/F03-dj-mix-engine.md), [F04](features/F04-ai-music-generation.md) |
| `dejavu/` + `.github/workflows/daily_scrape.yml` + `scraper_progress.json` | YouTube scraping with a third party's secrets; legal risk | [F05](features/F05-song-recognition.md) |
| Root `vercel.json` | Exact duplicate of `frontend/vercel.json` | [06 §2a](06-infrastructure-and-hosting.md) |
| Local-only AI notes: `COMPLETION_SUMMARY.md`, `CONTEXT.md`, `INTEGRATION_GUIDE.md`, `MEDLEYDB_*.md`, `QUICK_REFERENCE.md`, `START_HERE.md`, `prompt.txt`, `frontend/README.md` (Vite template) | Never tracked; outdated or irrelevant | — |

## Changed

| Change | Why |
|---|---|
| `.gitignore` rewritten | It ignored every `*.md` and `*.txt` file, including requirements and docs. It now ignores weights, audio, runtime data and secrets. |
| `frontend/src/api.js` reads `VITE_API_BASE_URL` | Removes the hard-coded `bharatverse11-automixbackend.hf.space` |
| `frontend/src/pages/ShazamPage.jsx` uses `API_BASE` | Removes the hard-coded `bharatverse11-song-detection.hf.space` |
| `hf_backend/.env` (gitignored, contains `HF_TOKEN`) moved to `/.env` | Keeps the owner's token locally; still gitignored |

## Resulting tree
```
/frontend   React app (Vercel)
/docs       this documentation
README.md   project overview
.gitignore
```
The backend is rebuilt from scratch in `/backend` and `/infra` following [07-roadmap.md](07-roadmap.md) Phase 1.
