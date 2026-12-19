# F08 — AI Lyrics

| | |
|---|---|
| **Page** | `LyricsPage.jsx` (currently a `setTimeout` mock that picks 1 of 3 canned texts) |
| **Phase** | 3 · **Priority** P1 · **Estimate** 4 dev-days |

## User story
I pick a genre (hiphop, pop, dance, ambient), a mood (chill, dark, hype, reflective) and a subject, optionally sync to one of my tracks (its BPM and genre), and get structured, singable lyrics I can copy or send straight to the Beat Generator.

## Design
- **LLM adapter** (`services/llm.py`): `complete(system, user, json_schema?) -> str`, with providers tried in order:
  1. **Groq** (free tier; `gpt-oss-20b` or Qwen-class; about 100 RPD on the free plan (V), so it suits dev and beta).
  2. **Gemini Flash / Flash-Lite** free tier (RPD unverified; check the dashboard).
  3. **Ollama + Qwen3** (Apache-2.0) self-hosted as a Modal CPU/GPU function. There are no rate limits, so this is the production default once volume grows.
- **Prompt:** the system prompt sets the role (professional songwriter), the output format (section headers `[Intro] [Verse 1] [Pre-Chorus] [Chorus] [Verse 2] [Bridge] [Outro]`, which are exactly what the page renders and what ACE-Step accepts) and the constraints:
  - 8–12 syllables per line at 80–100 BPM, fewer at higher BPM;
  - a chorus that repeats a hook;
  - no real artist names, no slurs;
  - English by default, with a language parameter for Hindi/Punjabi etc.
- **Rhythm-aware option:** if `file_id` is given, use F02's BPM and section lengths to set the number of bars per section (4 lines ≈ 8 bars).
- **Safety:** a provider moderation flag plus our own blocklist; refuse sexual content involving minors, hate and so on with a friendly error.
- **Caching:** hash of (params + model + temperature) → result for 24 h, which saves quota.

## API
`POST /v1/lyrics {genre, mood, subject, bpm?, file_id?, language?}` → `{lyrics, model}`. This is synchronous: an LLM call takes 2–8 s.

## Page changes required
- Call `api.generateLyrics(...)` instead of the mock.
- **New button: "Use in Beat Generator"**, which navigates to `generate` with the lyrics prefilled. This needs a tiny piece of shared state in `App.jsx`, like `tracks`.

## Acceptance criteria
- 50 sampled generations: 100% contain correctly formatted section headers; ≥ 90% are rated "singable" by the panel.
- p95 ≤ 8 s; provider failover tested.
- The output round-trips into F04 without manual editing.
