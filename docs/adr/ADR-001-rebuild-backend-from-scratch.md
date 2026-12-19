# ADR-001: Rebuild the backend from scratch; keep the frontend

- **Status:** Accepted (2026-12-19)
- **Context:** The inherited backend depended on third-party Hugging Face Spaces (MiniMax, a friend's recognition Space) and on a RapidAPI key. Its trained models were never committed, and the working copy was broken by a partial Gradio migration. The training notebooks used non-commercial datasets with leaky evaluation. The React frontend, by contrast, is polished and already deployed on the owner's Vercel account.
- **Decision:** Archive the old code in tag `legacy-v0`, delete it from `main`, and build a new backend (`/backend`) on our own accounts. Keep the frontend; change only its API adapter and URL configuration until Phase 3 page wiring.
- **Consequences:** No old code to maintain and a clear licence position. Some DSP ideas (bass-swap crossfade, LUFS mastering) are re-implemented rather than reused. The live site keeps working until we merge (see 06 §2a).
