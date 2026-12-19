# F10 — AI Cover Studio (any song, in your voice)

| | |
|---|---|
| **Page** | New: `CoverStudioPage.jsx` |
| **Plan** | [16 §4](../16-voice-studio-build-plan.md), phases V2–V4, V6 · **Priority** P0 (owner's priority) |

## User story
I search for a song (e.g. "Hum Tere Bin"), see the right track with its cover art and a preview, upload my copy of the song, pick my voice, choose the part I want (or the whole song), and adjust the key, the vocal/music balance and the fades. Then I listen to the song sung in my voice, with the original beat and music, compare it with the original, rate it and download it.

## Design
- **Search:** `GET /v1/songs/search?q=` → Deezer (keyless), with iTunes as fallback. Results are normalised to `{id, source, title, artist, album, cover_url, duration_s, preview_url}` and cached for 1 h. Metadata only: the full audio comes from the user's upload (decision of 2026-12-19). A `SongSource` interface leaves room for other sources later.
- **Job `cover`:** params `{source_file_id, song?: {title, artist, cover_url}, voice_id, start_s=0, end_s?, pitch_shift=auto|-12..12, vocal_gain_db=0, music_gain_db=0, fade_in_s=0.5, fade_out_s=2}`.
  1. Decode the upload and trim it to `[start_s, end_s]` (≤ 300 s).
  2. **Separate** vocals from music (fal Demucs `htdemucs`). Stems are cached by the SHA-256 of the trimmed audio, so the same song re-rendered with other settings or voices costs nothing.
  3. **Convert** the vocals through the voice agent (F12), which picks settings, scores the result and retries if similarity is low.
  4. **Mix** the converted vocals with the original music: gains, fades, peak-safe loudness.
  5. Save the result `{output_file_id, output_url, render_id, similarity, settings, stems: {vocals_original, vocals_converted, music}}`.
- **Auto key:** if the user's range differs from the singer's, the agent suggests a pitch shift (median F0 of the reference vs the source vocal, rounded to semitones and limited to ±7).

## Acceptance
- With mocks, the end-to-end test produces a mix of the requested length with both stems present.
- Live: a 30 s chorus renders in under 90 s warm. SECS of the converted vocal vs the reference is ≥ 0.6.
