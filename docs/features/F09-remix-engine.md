# F09 — Remix Engine

| | |
|---|---|
| **Page** | `RemixPage.jsx` (currently a `setTimeout` mock) |
| **Phase** | 3 · **Priority** P1 · **Estimate** 8 dev-days |

## User story
I pick one of my tracks and a target genre (Synthwave, Lo-fi, EDM, Acoustic) with optional tempo-matching, and get a remix that keeps the original vocal but has a brand-new instrumental.

## Pipeline (`remix` job)
1. **Stem separation:** `audio-separator` with htdemucs (GPU on Modal, about 10 s per song on L4) → vocals, drums, bass, other. Cached per file sha256, so other features reuse the stems.
2. **Target tempo:** if `tempo_match`, use the genre's canonical BPM (edm 128, synthwave 110, lofi 85, acoustic 75, which matches the page's mock values). Time-stretch the vocal stem with Rubber Band; if the ratio exceeds ±15%, use half/double time or keep the original BPM. Otherwise keep the original BPM.
3. **New instrumental:** ACE-Step **Vocal2BGM / `lego`** task: generate an accompaniment conditioned on the (stretched) vocal stem, with caption = genre recipe (from `styles.yaml`) + key from F02 + BPM.
4. **Mix down:**
   - align the vocal on the downbeat grid (F03 alignment code);
   - sidechain-duck the instrumental under the vocal by about 2 dB;
   - apply bus EQ;
   - master to -14 LUFS.
5. Return `{output_file_id, output_url, filename, original, styleName, bpm}` plus `stems_urls` for producers.

## Page changes required
- Real player and download; show the remix `bpm` (returned but currently not displayed).
- **New: "Download stems" (ZIP)**, which turns the remix page into a stem-separation tool too (new feature N1).

## Build steps
1. Stems service (`tasks/stems.py`) with cache. Shared with F03 (vocal clash) and F07.
2. Genre recipes in `styles.yaml`.
3. ACE-Step lego/vocal2bgm wrapper in the F04 provider (`task_type="lego"`, `src_audio`=vocals).
4. Mixdown module (reuses F03 transitions and mastering).
5. Panel test on 20 tracks × 4 genres: "vocal intact" ≥ 4/5; "sounds like {genre}" ≥ 3.5/5.

## Acceptance criteria
- Vocal timing drift against the new beat < 20 ms over the whole remix.
- p95 ≤ 120 s for a 3-minute song (warm GPU).
- Uses only stems from files the requester uploaded (ownership check).
