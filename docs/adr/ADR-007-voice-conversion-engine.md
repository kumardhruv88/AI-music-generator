# ADR-007: Seed-VC zero-shot singing voice conversion, self-hosted on Modal

- **Status:** Accepted (2026-12-19)
- **Context:** F10 and F11 need songs sung in a user's own voice. Three options were considered:
  1. **Per-voice trained models** (RVC v2, so-vits-svc). Every new user needs ~10+ min of clean audio and a GPU training run before the first result. This is the AICoverGen/Ultimate-RVC approach.
  2. **Zero-shot conversion** (Seed-VC). One 1–30 s reference, with no training. In third-party evaluation it beats RVC v2 on speaker similarity (SECS 0.74).
  3. **Hosted voice-changer APIs** (ElevenLabs etc.). These are built for speech, not singing, and are paid. The Replicate Seed-VC wrapper (`azer/seed-vc`) returns 404, so no reliable hosted Seed-VC exists.
- **Decision:** Use Seed-VC's f0-conditioned 44.1 kHz singing model, running on **our own Modal endpoint** (pinned commit; upstream was archived Nov 2025). The same container returns a speaker-similarity score. The backend uses it through a `VoiceConverter` protocol with a mock for local development. Per-user Seed-VC fine-tuning (100 steps ≈ 2 min on a T4) is the "graduation" step of the self-improving agent (F12).
- **Licence:** Seed-VC code is GPL-3.0. We run it as a network service and don't distribute it, so our own code stays unaffected. The weights' licence is unconfirmed (tracked in the risk register).
- **Consequences:**
  - A new user hears themselves within about a minute of enrolling.
  - We own the GPU endpoint (cold starts, cost alerts).
  - SoulX-Singer (Apache-2.0, zero-shot singing *synthesis*) is the candidate to replace the separate-then-convert path in F11.
