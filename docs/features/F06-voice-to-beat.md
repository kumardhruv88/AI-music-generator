# F06 — Voice-to-Beat (hum or beatbox → track)

| | |
|---|---|
| **Page** | `VoiceToBeatPage.jsx` (currently a `setTimeout` mock; the recording is never sent) |
| **Phase** | 3 · **Priority** P1 · **Estimate** 7 dev-days (includes page wiring) |

## User story
I hum a melody or beatbox a rhythm into my mic, pick an instrument (Synth Bass, Grand Piano, 808 Drums Only, Ambient Pad), a genre (Dark Trap, Lo-fi, Synthwave, Techno) and a BPM (70–160), and get a full beat built around my idea.

## Pipeline (`voice_to_beat` job)
1. **Ingest:** the webm recording is uploaded through F01 (≤ 30 s).
2. **Classify the input:** melodic (hum or whistle) vs percussive (beatbox), using a spectral-flatness and pitch-confidence ratio from torchcrepe.
3. **Melodic path:**
   - **basic-pitch** (Apache-2.0) gives note events (MIDI).
   - Quantise to the user's BPM: estimate the hummed tempo with Beat This! on the onsets, then time-scale to the target and snap to the 16th grid.
   - Key-fit: detect the key from the note histogram and snap out-of-key notes.
   - Render the melody with the chosen instrument: a FluidSynth + FluidR3 GM SoundFont (MIT) "sketch".
   - Send the sketch to **ACE-Step `cover`/`lego`** with caption = "{genre} beat, {instrument} lead, {bpm} BPM" and the sketch as reference audio. `audio_cover_strength` is about 0.5, which keeps the melody but restyles it.
4. **Percussive path:**
   - Onset detection classifies each hit as kick, snare or hat (spectral centroid bands; v2 uses a small classifier trained on our own recordings).
   - Build a 16-step pattern and render it with a drum kit (CC0 sample pack).
   - Feed it to ACE-Step as reference audio with a "drums only" caption when "808 Drums Only" is selected.
5. Master (shared module). Return `{output_file_id, output_url, title, duration, bpm, genre, midi_url}`. The MIDI download is a bonus for producers.

## Page changes required (approved exception)
- Send the recorded blob: `api.uploadFile`, then `api.voiceToBeat(fileId, {instrument, genre, bpm})`.
- Replace the Web-Audio fake "Play" with a WaveSurfer player on `output_url`; replace `alert("Mock download")` with a real download link and a "Download MIDI" link.
- Fix the recorder: label the blob with its real type (`audio/webm`), not `audio/wav`. Remove the "simulated recording" fallback and show a clear "microphone permission needed" state instead.

## Build steps
1. `symbolic/hum_to_midi.py` (basic-pitch + quantiser + key-fit), with tests on synthetic sine melodies.
2. `symbolic/beatbox.py` (onsets → 3-class → 16-step grid).
3. `symbolic/render.py` (FluidSynth via `pyfluidsynth`, or a pure-numpy fallback synth).
4. Modal task: CPU steps, then a GPU ACE-Step call (reuses the F04 provider).
5. `api.js`: `voiceToBeat()`; page wiring.
6. A usability test with 5 non-musicians: "does the result contain my melody?" ≥ 4/5.

## Acceptance criteria
- A 10 s hum of a known melody (for example "Happy Birthday") gives MIDI with ≥ 80% of notes within a semitone and on the grid.
- End-to-end p95 ≤ 60 s warm.
- Works in Chrome, Edge, Firefox and Safari (MediaRecorder codecs differ; ffmpeg handles all of them).
