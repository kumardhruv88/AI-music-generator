# F12 — Self-improving Voice Agent

| | |
|---|---|
| **Pages** | New: `MyVoicePage.jsx`; rating widgets on F10/F11 |
| **Plan** | [16 §4](../16-voice-studio-build-plan.md), phases V1, V5 |

## What "self-improving" means here (measurable, not marketing)
The agent improves **per voice** from three signals:
1. **Automatic score:** speaker similarity (SECS, the cosine of speaker embeddings, with the encoder named) between every converted vocal and the user's reference, plus a pitch-sanity check.
2. **Human feedback:** a 1–5 rating and tags ("doesn't sound like me", "robotic", "off-key", "great").
3. **More data:** every extra voice take the user adds is quality-scored; the best segments rebuild the reference.

## Loop
```
enrol (consent phrase + samples) → quality gate → curated reference (≤ 25 s)
      │
render request → policy picks settings (Thompson-sampling bandit over preset arms:
      │          diffusion steps × CFG rate × auto-key on/off; per-voice posterior,
      │          global prior for cold start)
      ▼
convert → score SECS → below threshold? retry once with the next-best arm (bounded cost)
      ▼
deliver → user rates → reward = 0.7·rating + 0.3·SECS (normalised) → posterior update
      ▼
insights: quality trend, winning settings, "add a take singing higher notes"
      ▼
graduation (later): ≥ 3 min of clean audio → Seed-VC fine-tune on Modal → A/B vs zero-shot
```

## Consent and abuse prevention (industry standard)
- A profile can only be created from a **live consent recording**. The user reads a random phrase aloud; Groq Whisper transcribes it, and it must match (fuzzy ratio ≥ 0.8). The phrase, transcript, time and client are stored.
- Profiles are bound to their creator and can't be shared or used by others. They can be deleted (with their samples) at any time.
- Requests for real artists' voices are blocked (guardrail `ARTIST_IMPERSONATION`).
- Planned: watermark all outputs (AudioSeal).

## Data
`voice_profiles(id, client_id, name, consent{phrase, transcript, score, at}, reference_file_id, reference_version, stats{…}, policy{arm → alpha, beta})`, `voice_samples(id, profile_id, file_id, quality{…}, used_in_reference)`, `renders(id, kind, profile_id, arm, similarity, output_file_id, …)`, `render_feedback(render_id, rating, tags, at)`.
