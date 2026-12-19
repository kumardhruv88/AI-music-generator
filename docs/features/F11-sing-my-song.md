# F11 — Sing My Song (our AI song, in your voice)

| | |
|---|---|
| **Page** | New: `SingMySongPage.jsx` |
| **Plan** | [16 §4](../16-voice-studio-build-plan.md), phases V4, V6 |

## User story
I describe a song ("a happy birthday song for my sister, Bollywood pop"), choose genre, mood and a short duration, and get original lyrics plus music, sung in my own voice.

## Design
- **Job `voice_song`:** params `{prompt, genre, mood, language, vocal_language, duration=30 (15–60), voice_id, bpm?, seed?}`.
  1. **Lyrics** (F08, structure `short`), through all guardrail layers.
  2. **Song with vocals** (F04, ACE-Step) from the lyrics and a caption.
  3. **Separate** the vocals from the generated song.
  4. **Convert** the vocals to the user's voice through the agent (F12).
  5. **Mix** and save. The result includes the title, lyrics, similarity and render_id.
- Duration is capped at 60 s: generation, separation and conversion all scale with length, and short songs keep the wait near a minute.
- **v2 candidate:** SoulX-Singer zero-shot singing synthesis (lyrics + melody → the user's voice directly) removes the separate/convert steps ([ADR-007](../adr/ADR-007-voice-conversion-engine.md)).
