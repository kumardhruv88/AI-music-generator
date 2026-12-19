# F05 — Song Recognition ("Shazam AI")

| | |
|---|---|
| **Page** | `ShazamPage.jsx` |
| **Phase** | 2 · **Priority** P0 (the only feature users have seen working) · **Estimate** 9 dev-days |
| **Old implementation** | The page posts a 10 s `audio/webm` recording to a **friend's HF Space** (`bharatverse11-song-detection`) that we don't control. That Space runs the **Dejavu** algorithm (vendored in `dejavu/`) over a SQLite `fingerprints.db`. The DB is filled by a daily GitHub Action (`daily_scrape.yml`) that **downloads songs from YouTube with yt-dlp**: 2 playlists plus the top 25 songs of 20 Bollywood/Western artists. |

## Why we can't just copy it
1. **Not ours.** The Space and the DB belong to someone else and can disappear at any time.
2. **Legal.** Downloading copyrighted audio from YouTube breaches YouTube's ToS and is a copyright risk for a company. We will **not** rebuild the scraper.
3. **Scale.** SQLite on an ephemeral HF disk doesn't persist, and Dejavu's MySQL-era schema stores hashes as hex strings, which wastes space.

## Strategy: hybrid recognition
```
recording (webm, 10 s)
   → ffmpeg → 11,025 Hz mono
   → 1) our fingerprint index (own / licensed catalogue)    ~200 ms
         match score ≥ threshold → return "catalogue" result
   → 2) else AudD API (global commercial catalogue)         ~1–2 s
         found → return "audd" result (+ cache the metadata in `songs`)
   → 3) else {status:"not_found"}
```
- **Tier 1, our index:** songs we have rights to fingerprint. That covers the team's and partner labels' catalogues, royalty-free and CC-BY libraries (Jamendo/FMA CC-BY, with attribution stored), every **AutoMixAI-generated track** (so users can identify our outputs), and tracks users upload with a "make recognisable" consent flag. Fingerprints are a derived, non-reversible representation. Legal (L3) still confirms the catalogue policy.
- **Tier 2, AudD:** covers mainstream songs, including Bollywood. Pricing (V): 300 free requests over a 14-day trial, then $5/mo per 1,000 requests. We cap usage per user per day and cache results by fingerprint, so repeat lookups of the same song are free.

## Fingerprinting algorithm (our implementation, `automix_core/fingerprint/`)
The Dejavu / Wang (Shazam 2003) constellation method, re-implemented cleanly:
1. Resample to 11,025 Hz mono. STFT with window 1024 and hop 256 (≈ 23 ms). Log magnitude.
2. **Peak picking:** 2-D maximum filter (neighbourhood about 15×15) plus an amplitude floor, giving about 30 peaks/s.
3. **Pairing:** each anchor peak pairs with up to 10 peaks in a target zone (Δt 1–64 frames, Δf ±64 bins).
4. **Hash** = `(f1 : 9 bits, f2 : 9 bits, Δt : 6 bits)` packed into a 32-bit int, stored as `(hash INT, song_id INT, offset INT)`. That is about 12 bytes per row before the index, about 5–6× smaller than Dejavu's SHA1-hex rows.
5. **Matching:** look up all query hashes (`WHERE hash = ANY(:hashes)`), compute `delta = db_offset − query_offset` per song, and take the largest histogram bin. Confidence = top-bin count / number of query hashes. Require the count ≥ 15 and ≥ 3× the second-best song.
6. Robustness tests: add noise at SNR 0–10 dB, ±3% speed change (a DJ pitch fader; handle it by also querying with ±2% resampled versions), and phone-mic recordings.

**Storage budget:** about 30 peaks/s × 10 pairs ≈ 300 hashes/s → about 54k rows per 3-min song ≈ 1 MB with the index. Neon's free 1 GB holds about 800–900 songs. Beyond that, use Neon paid or a dedicated Postgres. At 100k+ songs, move to an in-memory inverted index (sharded `numpy` / `faiss`-style) built from Postgres at startup.

## Hosting
- Matching is an **in-API synchronous endpoint** (`POST /v1/recognize`). It is CPU-light (fingerprinting 10 s takes about 100 ms) and needs an always-on instance to avoid cold starts; this is a key reason to move the API to a paid always-on instance at beta.
- Catalogue ingestion is a batch Modal CPU job (`fingerprint_ingest`), started from an admin CLI: `uv run automix catalogue add ./licensed_music --licence "CC-BY-4.0" --source jamendo`.

## Build steps
1. Port the algorithm into `fingerprint/peaks.py`, `hashing.py` and `matcher.py`, with parity tests against the vendored Dejavu on 20 songs (same matches).
2. Postgres schema for `songs` and `fingerprints`, plus the `hash` index.
3. Ingestion CLI and Modal batch job, idempotent by audio sha256.
4. `/v1/recognize` endpoint: ffmpeg webm decode, Tier 1, then Tier 2 (AudD adapter with timeout, retries and a monthly budget guard).
5. Seed catalogue: about 500 CC-BY tracks plus all generated outputs. Licence metadata is stored per song.
6. Frontend:
   - set `ShazamPage.jsx` `BACKEND_URL` to `import.meta.env.VITE_API_BASE_URL`;
   - **map `cover`, `album`, `release_date`, `spotify` and `apple_music` from the response** (today they are forced to `null`), a small page improvement.
7. Accuracy harness: 200 test clips (10 s; clean, noisy and phone-recorded) → report precision and recall per tier.

## Acceptance criteria
| Metric | Target |
|---|---|
| Tier 1 top-1 accuracy, clean 10 s clips of catalogue songs | ≥ 98% |
| Tier 1 accuracy, phone recordings in a noisy room | ≥ 85% |
| False positives on songs not in the catalogue (Tier 1) | ≤ 1% |
| p95 latency, Tier 1 hit | ≤ 1.5 s end to end |
| p95 latency, Tier 2 fallback | ≤ 4 s |
| AudD spend | Capped by a budget guard; alert at 80% |

## Transition plan
The friend's Space keeps answering the current production page until our `/v1/recognize` passes the acceptance tests on staging. Then the frontend switches with one commit. **After that commit, no code references `bharatverse11-*`.**

## Future (Phase 5)
- **Continuous listening:** send 3 s chunks every 3 s and stop at the first confident match; faster results.
- **Humming search:** query by melody using basic-pitch → MIDI → interval-sequence matching against generated tracks.
