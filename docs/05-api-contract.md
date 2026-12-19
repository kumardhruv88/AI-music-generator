# 05 — API Contract

The frontend pages must keep working unchanged. This contract therefore has two layers:

1. **v1 job API.** This is what we build and what `api.js` uses internally.
2. **The `api.js` adapter.** It returns exactly the response shapes that the existing pages read. Those shapes were extracted field by field from the page code and are listed in the tables below.

Conventions:
- JSON is `snake_case`.
- Errors use a non-2xx status and the body `{"detail": "human readable message", "code": "MACHINE_CODE"}`. The pages read `err.detail`.
- Every response that produces audio includes both `output_file_id` and an absolute `output_url`, which is a presigned R2 URL valid for 1 h.
- The base URL comes from `VITE_API_BASE_URL`.

## 1. Endpoints

| Method | Path | Body | Response | Sync/async |
|---|---|---|---|---|
| GET | `/health` | – | `{status:"ok", version}` | sync |
| POST | `/v1/files` | multipart `file` | `UploadResponse` | sync (≤ 50 MB) |
| GET | `/v1/files/{id}/url` | – | `{url, expires_at}` | sync |
| POST | `/v1/jobs` | `{type, params}` | `202 {job_id, status}` | async |
| GET | `/v1/jobs/{id}` | – | `Job` | sync |
| POST | `/v1/recognize` | multipart `file` (webm/opus, wav, mp3; ≤ 20 s) | `RecognizeResponse` | sync (≤ 5 s target) |
| POST | `/v1/lyrics` | `LyricsRequest` | `{lyrics, model}` | sync (≤ 10 s) |
| GET | `/v1/stats` | – | `{tracks, analyses, mixes, generations}` | sync (Phase 4, dashboard) |
| — | `/upload`, `/analyze`, `/mix`, `/generate-ai`, `/output/{id}`, `/recognize` | legacy shapes | legacy shapes | **Compatibility layer.** Waits internally for the job, with a 120 s timeout. |

`Job` = `{job_id, type, status: "queued"|"running"|"succeeded"|"failed", progress: 0..1, stage: string, result: object|null, error: {detail, code}|null, created_at, updated_at}`

### Job types and params

| `type` | `params` | `result` |
|---|---|---|
| `analyze` | `{file_id}` | `AnalysisResult` (§2) |
| `mix` | `{file_id_a, file_id_b, crossfade_duration=8, bass_boost=0, brightness=0, vocal_boost=0, pan_a=0, pan_b=0, eq_transition=true}` | `MixResult` |
| `generate` | `{prompt, lyrics="", duration=30, bpm?, key?, seed?, instrumental?}` | `GenerateResult` |
| `voice_to_beat` | `{file_id, instrument: synth\|piano\|drums\|ambient, genre: trap\|lofi\|synthwave\|techno, bpm}` | `{output_file_id, output_url, title, duration, bpm, genre, midi_url}` |
| `style_transfer` | `{file_id, style_id, intensity: 10..100}` | `{output_file_id, output_url, filename, original, styleName, duration}` |
| `remix` | `{file_id, genre: synthwave\|lofi\|edm\|acoustic, tempo_match: bool}` | `{output_file_id, output_url, filename, original, styleName, bpm}` |
| `stems` (internal/Phase 5) | `{file_id, model}` | `{stems: {vocals, drums, bass, other}: url}` |

## 2. Response shapes the existing pages read

### UploadResponse (UploadPage)
```json
{ "file_id": "3f2a…", "filename": "song.mp3", "duration": 213.4, "message": "File uploaded successfully." }
```
The page accepts `.wav .mp3 .flac .ogg .m4a .aac`. The server re-validates with `ffprobe`.

### AnalysisResult (AnalyzePage)
| Field | Type | Required | Notes |
|---|---|---|---|
| `file_id` | str | ✓ | |
| `bpm` | float | ✓ | page calls `.toFixed(1)` |
| `beat_times` | float[] (s) | ✓ | drawn as markers |
| `duration` | float | ✓ | |
| `sample_rate` | int | | |
| `energy` | `"low"\|"medium"\|"high"` | | |
| `mood` | one of: angry, dark, energetic, epic, euphoric, happy, mysterious, relaxing, romantic, sad, scary, glamorous, uplifting, sentimental, calm, melancholic, intense, neutral | | CLAP labels must map onto these keys |
| `has_vocals` | bool | | |
| `dominant_instrument` | str | | `"unknown"` hides the card |
| `instrument_confidence` | 0–1 | | |
| `instruments_top3` | `[{instrument, confidence}]` | | |
| `genre` | one of: hiphop, trap, edm, rock, metal, jazz, reggae, dnb, ambient, afrobeats, funk, latin, blues, classical, country, disco, pop | | `"unknown"` hides the card |
| `genre_confidence` | 0–1 | | |
| `genre_top3` | `[{genre, confidence}]` | | |
| `tags` | str[] | | |
| `tag_scores` | `[{tag, score}]` | | |
| **new** `key`, `camelot`, `key_confidence`, `downbeat_times`, `loudness_lufs` | | | Ignored by the current UI; used by the Mix planner and future UI |

### MixResult (MixPage)
```json
{ "output_file_id": "…", "output_url": "https://…", "duration": 412.3,
  "bpm_a": 124.0, "bpm_b": 126.1, "target_bpm": 124.0,
  "transition": {"start_s": 180.2, "length_bars": 16, "key_compatible": true}, "message": "Mix generated successfully." }
```
`bpm_a`, `bpm_b`, `target_bpm` and `duration` are **required** (the page calls `.toFixed`). `transition` is new and optional.

### GenerateResult (BeatGeneratorPage)
```json
{ "output_file_id": "…", "output_url": "https://…", "prompt": "…", "duration": 30.0,
  "model": "ace-step-1.5-turbo", "sample_rate": 44100, "seed": 1234, "message": "AI beat generated successfully." }
```
The UI duration slider is 10–47 s. The backend accepts 5–240 s, so the slider can be widened later without an API change. The UI's `steps` and `cfg` sliders are display-only today. The API ignores unknown fields and maps them to provider settings only if they are sent.

### RecognizeResponse (ShazamPage)
```json
{ "status": "found", "title": "…", "artist": "…", "album": "…", "cover": "https://…",
  "release_date": "2019-05-01", "spotify": "…", "apple_music": "…", "confidence": 0.91,
  "offset_s": 42.3, "source": "catalogue|audd" }
```
`status` is `"found"`, `"not_found"` or `"error"`, the last with a `message`. The page currently reads only `status`, `title`, `artist`, `confidence` and `message`.

### Lyrics (LyricsPage, Phase 3)
Request: `{genre: hiphop|pop|dance|ambient, mood: chill|dark|hype|reflective, subject: str, bpm?: int, file_id?: str}`
Response: `{lyrics: "[Intro]\n…\n[Verse 1]\n…", model: "groq/…"}`. This is a plain string with section headers in the format the page already renders. The same tags are valid ACE-Step lyric input.

## 3. `frontend/src/api.js` adapter spec

The method names and arguments stay identical, so pages need no changes:

```js
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

async function runJob(type, params, { timeoutMs = 300_000, intervalMs = 1500 } = {}) {
  const { job_id } = await post("/v1/jobs", { type, params });
  // poll until succeeded/failed; throw new Error(job.error.detail) on failure
  // resolve with job.result
}

export const api = {
  uploadFile: (file) => postMultipart("/v1/files", file),
  analyzeFile: (fileId) => runJob("analyze", { file_id: fileId }),
  mixTracks: (a, b, cf = 8, o = {}) => runJob("mix", { file_id_a: a, file_id_b: b, crossfade_duration: cf,
      bass_boost: o.bassBoost ?? 0, brightness: o.brightness ?? 0, vocal_boost: o.vocalBoost ?? 0,
      pan_a: o.panA ?? 0, pan_b: o.panB ?? 0, eq_transition: o.eqTransition !== false }),
  generateBeatAI: (prompt, lyrics = "", duration = 60) => runJob("generate", { prompt, lyrics, duration }),
  recognizeSong: (blob) => postMultipart("/v1/recognize", blob),
  getOutputUrl: (fileId) => `${API_BASE}/v1/files/${fileId}/download`,   // 302 → presigned URL
};
export { API_BASE };
```
The `@gradio/client` dependency is removed. `ShazamPage.jsx` changes only its `BACKEND_URL` constant, to `import.meta.env.VITE_API_BASE_URL`, and the path becomes `/v1/recognize`. Alternatively, the `/recognize` compatibility route keeps the path unchanged.

## 4. Versioning and docs
- Every breaking change gets a `/v2` prefix. Compatibility routes are removed only after the frontend migrates.
- FastAPI serves OpenAPI at `/docs`. CI exports `openapi.json` to `docs/openapi.json`, and contract tests in `backend/tests/contract/` assert the field tables above.
