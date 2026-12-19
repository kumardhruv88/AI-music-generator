# F07 — Style Transfer

| | |
|---|---|
| **Page** | `StyleTransferPage.jsx` (currently a `setTimeout` mock) |
| **Phase** | 3 · **Priority** P1 · **Estimate** 6 dev-days |

## User story
I choose one of my uploaded tracks and a production style, set an intensity of 10–100%, and get the same song re-produced in that style.

## Legal fix first (decision L4)
The page offers **Metro Boomin, Kanye West, Daft Punk and Hans Zimmer**. Marketing a feature as "sound like <real artist>" creates right-of-publicity and false-endorsement risk, and the prompt filter in F04 blocks artist names anyway. Rename the styles to generic descriptors while keeping the vibe and the `id`:

| id (unchanged) | Old label | New label | Caption sent to the model |
|---|---|---|---|
| `metro` | Metro Boomin | **Dark Trap** | dark atmospheric trap, heavy 808 sub bass, rolling hi-hats, eerie bells, minor key |
| `kanye` | Kanye West | **Soul-Sample Hip-Hop** | chopped soul sample, boom bap drums, warm vinyl, gospel chords |
| `daft` | Daft Punk | **French House** | filtered disco house, four-on-the-floor, vocoder, funky bass, sidechain pump |
| `zimmer` | Hans Zimmer | **Epic Cinematic** | epic orchestral, huge drums, brass swells, string ostinato, cinematic build |

The style catalogue lives in `generation/styles.yaml`, served by `GET /v1/styles`, so new styles need no frontend deploy.

## Pipeline (`style_transfer` job)
1. Take a segment of the source: the first 60 s by default, or the most energetic 60 s based on F02 sections. The full track is a paid-tier option.
2. **ACE-Step `cover`** task:
   - `src_audio` = the segment;
   - caption = the style caption plus the source key and BPM from F02;
   - `audio_cover_strength` = `1 − intensity/100 × 0.8`. 10% intensity stays close to the original; 100% is a strong restyle.
3. Optional (Phase 3b): split the source into stems first and keep the original **vocals** on top of the restyled instrumental, which preserves the song's identity. Uses F09's pipeline.
4. Master, then return `{output_file_id, output_url, filename, original, styleName, duration}`.

## Page changes required
- New labels (from `/v1/styles`).
- A real player and download for `output_url`; remove the fake progress bar and the `alert`.
- An A/B toggle "Original / Styled" (both URLs available); a small but high-value UX improvement.

## Acceptance criteria
- On 20 test tracks × 4 styles, a listener panel rates "recognisably the same song" ≥ 3.5/5 at 50% intensity and "matches the style" ≥ 3.5/5 at 80% intensity.
- p95 ≤ 75 s for a 60 s segment (warm).
- No artist names in any request or response.
