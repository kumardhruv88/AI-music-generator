# F01 — Upload and Track Library

| | |
|---|---|
| **Page** | `UploadPage.jsx` (plus the shared `tracks` state in `App.jsx`) |
| **Phase** | 1 · **Priority** P0 (every other feature depends on it) · **Estimate** 4 dev-days |
| **Old implementation** | Saved the file to `/tmp` on an HF Space, which was lost on restart. Validated by file extension only. |

## User story
As a creator, I drop one or more audio files and see them in my library with their duration, so I can analyse, mix or remix them.

## Design
1. The browser POSTs a multipart `file` to `/v1/files`. The UI uploads files one at a time, which matches today's behaviour.
2. The API streams the upload to a temp file, enforcing a 50 MB limit while streaming rather than after reading the whole body.
3. `ffprobe` validates that the file is real audio and reads its duration, sample rate and channels. It rejects anything over 15 min or without an audio stream.
4. The API computes a `sha256`. If the same owner already has that hash, it returns the existing `file_id` (deduplication; analysis cache hit).
5. The original goes to R2 at `uploads/{owner}/{file_id}.{ext}`. A **normalised working copy** is also written: 44.1 kHz stereo FLAC at `work/{file_id}.flac`. Every worker reads this copy, so ffmpeg decoding never runs twice.
6. A `files` row is inserted with `expires_at = now + 7d` for anonymous owners.
7. The response is `UploadResponse` ([05](../05-api-contract.md)).

The normalisation in step 5 runs inline: about 1–2 s on CPU for a 4-minute song. If p95 upload latency goes above 5 s, move it into a job.

## Tech
FastAPI `UploadFile` (spooled), `ffmpeg`/`ffprobe` subprocess with timeouts, `boto3` S3 client pointed at R2/MinIO, SQLAlchemy.

## Build steps
1. `automix_core.io.probe(path) -> AudioInfo` and `normalize(path, out) -> AudioInfo`, with unit tests on fixtures (wav, mp3, m4a, a corrupt file, a non-audio file renamed `.mp3`).
2. `services/storage.py`: `put`, `presign_get`, `delete`. MinIO in docker-compose; R2 in staging and production.
3. Alembic migration for `files`.
4. `routers/files.py` with streaming size guard, dedup and error codes (`UNSUPPORTED_MEDIA`, `TOO_LARGE`, `TOO_LONG`).
5. Compatibility route `POST /upload`.
6. `GET /v1/files/{id}/download` → 302 to a presigned URL. `DELETE /v1/files/{id}`.
7. Lifecycle: an R2 lifecycle rule deletes objects after 7 days, plus a nightly job that deletes expired rows.
8. In `api.js`: `uploadFile` → `/v1/files`.

## Acceptance criteria
- Uploading a 10 MB MP3 returns 200 with `duration` within ±0.1 s of `ffprobe`, p95 < 3 s on staging.
- A renamed `.txt` file returns 415 `UNSUPPORTED_MEDIA`. A 60 MB file returns 413 before the whole body is read.
- Re-uploading the same file returns the same `file_id`.
- The file is gone from R2 and the DB 7 days after upload, for anonymous users.

## Improvements over the old version
- Persistent storage instead of `/tmp`.
- Real content validation, not just the extension.
- Deduplication and caching.
- Expiring presigned download links.
- **UI improvement (optional, Phase 4):** persist the `tracks` list via `GET /v1/files?owner=me`, so the library survives a page reload.
