# 14 — New Features and Improvements (product backlog)

These are proposed on top of the 10 existing pages, written from a creator's and a DJ's point of view. Each idea reuses the platform from Phases 1–3, so its marginal cost is low.

**Prioritisation (RICE-lite):**
- Value: H / M / L.
- Effort in dev-days.
- Phase: the earliest sensible phase.

## New features

| ID | Feature | User value | Builds on | Value | Effort | Phase |
|---|---|---|---|---|---|---|
| **N1** | **Stem Splitter**: upload a song, download vocals / drums / bass / other | One of the most-used tools by DJs and producers; cheap once the stems service exists | F09 stems | H | 3 | 3 |
| **N2** | **Key & BPM Finder + Camelot wheel**: analysis card plus an interactive wheel that highlights compatible library tracks | Core DJ prep workflow | F02 | H | 3 | 2 |
| **N3** | **Auto-DJ Set Builder**: select 5–20 tracks; the system orders them by key and BPM compatibility and renders a continuous mix with a cue sheet | Turns the mixer into a set generator, the flagship "AutoMix" promise | F02, F03 | H | 8 | 4 |
| **N4** | **Transition Preview**: render only the 30 s around the transition in about 5 s, then the full mix | Faster iteration, fewer wasted compute minutes | F03 | M | 2 | 3 |
| **N5** | **Loop & One-Shot Generator**: 2–8 bar loops and drum one-shots, tempo-synced, exported as WAV | Producers' daily need; Stable Audio Open Small runs on CPU | F04 | M | 4 | 4 |
| **N6** | **Extend / Fix a section**: extend a generated song or regenerate bars 16–24 (ACE-Step complete/repaint) | Turns one-shot generation into an editing workflow | F04 | H | 4 | 4 |
| **N7** | **Accounts + persistent library**: sign in, keep tracks, analyses, mixes and generations across devices | Required for retention and monetisation | Platform | H | 5 | 4 |
| **N8** | **Project history**: every generation and mix with its parameters and seed; one-click "remix this" | Reproducibility, power users | N7 | M | 3 | 5 |
| **N9** | **Lyrics → Song in one click**: "Use in Beat Generator" from the Lyrics page | Connects two features into a workflow | F04, F08 | H | 1 | 3 |
| **N10** | **Practice Mode for DJs**: show the beat grid, phrase markers and suggested mix points on the waveform | Educational; differentiator | F02 sections | M | 4 | 5 |
| **N11** | **Mastering-as-a-service**: upload a mix and get a -14 LUFS, -1 dBTP master with a before/after A/B | Reuses the F03 mastering chain; easy upsell | F03 | M | 2 | 4 |
| **N12** | **Continuous / faster recognition**: chunked 3 s streaming, stopping at the first confident match | Shazam-like speed | F05 | M | 3 | 5 |
| **N13** | **Export to DAW**: MIDI (Voice-to-Beat, drum patterns), stems and a tempo map in a ZIP | Pro workflow; lock-in | F06, N1 | M | 2 | 5 |
| **N14** | **Public share links**: share a generated track or mix with a waveform page (generated content only, per R13) | Growth loop | N7 | H | 3 | 5 |
| **N15** | **Usage-based plans**: free daily credits, Pro tier with longer songs, WAV, stems and priority GPU | Revenue | N7, metering | H | 5 | 5 |

## Frontend improvements (no redesign)

| ID | Improvement | Why | Effort |
|---|---|---|---|
| U1 | Shared `<JobProgress>` with stage names and a cancel button | Long jobs need feedback (D6) | 1 |
| U2 | Shared `<WaveformPlayer>` with A/B (original vs result) | Removes duplicated WaveSurfer code; better UX (D2) | 1.5 |
| U3 | Map all recognition fields (cover, album, year, Spotify / Apple Music links) on ShazamPage | Data already returned; currently forced to `null` | 0.5 |
| U4 | Show key / Camelot / sections on AnalyzePage | Uses the new analysis fields | 1 |
| U5 | Send the BeatGen `steps` and `cfg` sliders; show `result.model`; add BPM, key, instrumental controls; widen duration to 240 s | The sliders are display-only today | 1 |
| U6 | Fix the mobile menu toggle (D4), focus rings and ARIA labels (D8), contrast (D3) | Accessibility, mobile | 1 |
| U7 | Hash routing so refresh and deep links work (D5) | Basic web hygiene | 1 |
| U8 | Lazy-load the Three.js hero (D7) | Smaller initial bundle | 0.5 |
| U9 | Real Dashboard stats from `/v1/stats` (mixes created, AI generations) | Currently hard-coded to 0 | 0.5 |
| U10 | Rename artist-named styles to generic styles (L4) | Legal | 0.25 |
| U11 | Toast notifications plus friendly error messages mapped from API `code`s | Polish | 0.5 |

## Recommended order after M3
N9 → U1/U2/U3 → N1 → N2 → N4 → N7 → N3 → N6 → N11 → N15.
