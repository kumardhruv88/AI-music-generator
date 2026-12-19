# ADR-003: ACE-Step 1.5 as the primary music-generation model

- **Status:** Accepted, conditional on licence confirmation (L1) (2026-12-19)
- **Context:** MiniMax closed its music API to new users. MusicGen, YuE and MERT weights are non-commercial. We need text-to-music with vocals and lyrics, style transfer, remixing (vocal → accompaniment) and editing, within about 6 GB VRAM for local development.
- **Decision:** Use ACE-Step 1.5 (2B turbo DiT plus the LM planner): MIT code, weights tagged MIT, tasks text2music / cover / repaint / lego / extract / complete. Use HeartMuLa-oss-3B (Apache-2.0) as the contingency and fal.ai-hosted ACE-Step as the overflow fallback, all behind a `MusicProvider` interface.
- **Consequences:** One model family serves F04, F06, F07 and F09, which simplifies ops. The public launch is blocked until the weights licence is confirmed in writing. Phase 3.1 runs a benchmark spike, and its results are appended here.
