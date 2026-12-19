/**
 * AutoMixAI API Client
 *
 * The backend URL comes from VITE_API_BASE_URL (see frontend/.env.example).
 * Defaults to the local API during development.
 * Contract: docs/05-api-contract.md
 */

export const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/$/, "");

/**
 * Anonymous, persistent id for this browser. It scopes the track library and voice profiles
 * until real accounts exist (docs/07 Phase H). Not a secret, never used for auth.
 */
function getClientId() {
  const KEY = "automix_client_id";
  try {
    let id = localStorage.getItem(KEY);
    if (!id) {
      id = crypto.randomUUID().replace(/-/g, "");
      localStorage.setItem(KEY, id);
    }
    return id;
  } catch {
    return "anonymous"; // storage blocked (private mode): fall back to a shared bucket
  }
}

export const CLIENT_ID = getClientId();

/** fetch() against the API with the client id attached. */
export function apiFetch(path, init = {}) {
  const headers = new Headers(init.headers || {});
  headers.set("X-Client-Id", CLIENT_ID);
  return fetch(`${API_BASE}${path}`, { ...init, headers });
}

async function postJSON(path, body, fallbackMessage) {
  const res = await apiFetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || fallbackMessage);
  }
  return res.json();
}

let capabilitiesPromise = null;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const MUSIC_SPACE = "https://victor-ace-step-jam.hf.space";

/** Run the ACE-Step ZeroGPU Space from the browser (Gradio REST + SSE); resolves to a Blob. */
async function browserSpaceGenerate({ prompt, lyrics, duration, inference_steps, guidance_scale }) {
  const data = [prompt, (lyrics || "").trim() || "[Instrumental]", Number(duration) || 30,
    inference_steps || 8, guidance_scale || 7.0, -1, "", 0.8];
  const submit = await fetch(`${MUSIC_SPACE}/gradio_api/call/generate`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ data }),
  });
  if (!submit.ok) throw new Error("The free GPU is busy. Please try again in a minute.");
  const { event_id } = await submit.json();
  const stream = await fetch(`${MUSIC_SPACE}/gradio_api/call/generate/${event_id}`);
  const text = await stream.text(); // the stream closes once the result (or an error) is sent
  let event = null;
  for (const line of text.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:") && event === "complete") {
      const out = JSON.parse(line.slice(5));
      const url = Array.isArray(out) ? (typeof out[0] === "string" ? out[0] : out[0]?.url) : null;
      if (!url) break;
      return (await fetch(url)).blob();
    } else if (line.startsWith("data:") && event === "error") {
      throw new Error("Today's free GPU time is used up on this network. It resets daily; "
        + "please try again later.");
    }
  }
  throw new Error("Generation failed. Please try again.");
}

export const api = {
  /**
   * Write song lyrics from a prompt (LLM gateway with guardrails).
   * @param {{prompt?, subject?, genre?, mood?, language?, bpm?, structure?, title?}} params
   * @returns {Promise<{title, lyrics, sections, provider, model}>}
   */
  generateLyrics(params) {
    return postJSON("/v1/lyrics", params, "Lyrics generation failed");
  },

  /**
   * Submit a background job ("generate" = prompt to music, "song" = prompt to lyrics + song).
   * @returns {Promise<{job_id, status}>}
   */
  submitJob(type, params) {
    return postJSON("/v1/jobs", { type, params }, "Could not start the job");
  },

  /** @returns {Promise<{job_id, status, progress, stage, result, error}>} */
  async getJob(jobId) {
    const res = await apiFetch(`/v1/jobs/${jobId}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Could not read job status");
    }
    return res.json();
  },

  /**
   * Submit a job and poll until it finishes. Resolves with job.result.
   * @param {(job) => void} [onProgress] - called with each status update
   */
  async runJob(type, params, { onProgress, intervalMs = 1500, timeoutMs = 15 * 60 * 1000 } = {}) {
    const { job_id } = await api.submitJob(type, params);
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const job = await api.getJob(job_id);
      onProgress?.(job);
      if (job.status === "succeeded") return job.result;
      if (job.status === "failed") throw new Error(job.error?.detail || "Generation failed");
      await sleep(intervalMs);
    }
    throw new Error("Generation is taking longer than expected. Please try again.");
  },

  /**
   * Prompt to music. Lyrics are optional (empty = instrumental).
   * @returns {Promise<{output_file_id, output_url, caption, lyrics, duration, bpm, key, seed, provider, model}>}
   */
  /** Fresh generation on the free GPU Space, called from this browser (the visitor's own
   * allowance), then saved to the library like a server render. */
  async generateInBrowser(params, onProgress) {
    onProgress?.({ status: "running", stage: "generating on the free GPU from your browser", progress: 0.2 });
    const audio = await browserSpaceGenerate(params);
    onProgress?.({ status: "running", stage: "saving", progress: 0.9 });
    const name = `${(params.prompt || "beat").slice(0, 40).replace(/[^\w ]+/g, "").trim() || "beat"}.wav`;
    const saved = await api.uploadFile(new File([audio], name, { type: audio.type || "audio/wav" }));
    return {
      output_file_id: saved.file_id,
      output_url: `${API_BASE}/v1/files/${saved.file_id}/download`,
      duration: saved.duration || params.duration,
      model: "acestep-v15-xl-turbo",
      provider: "hfspace-browser",
      seed: -1,
    };
  },

  /** MusicGen-small in this browser (opt-in: ~500 MB model download, cached), saved to the
   * library like any other render. Instrumentals only. */
  async generateOnThisDevice(params, onProgress) {
    const { generateOnDevice, ON_DEVICE_MODEL } = await import("./lib/onDeviceMusic.js");
    const seconds = Math.min(params.duration || 15, 30);
    const audio = await generateOnDevice(params.prompt, seconds, onProgress);
    onProgress?.({ status: "running", stage: "saving", progress: 0.95 });
    const name = `${(params.prompt || "beat").slice(0, 40).replace(/[^\w ]+/g, "").trim() || "beat"} (on device).wav`;
    const saved = await api.uploadFile(new File([audio], name, { type: "audio/wav" }));
    return {
      output_file_id: saved.file_id,
      output_url: `${API_BASE}/v1/files/${saved.file_id}/download`,
      duration: saved.duration || seconds,
      model: ON_DEVICE_MODEL.id.split("/").pop(),
      provider: "on-device",
      seed: -1,
    };
  },

  async generateMusic(params, onProgress) {
    try {
      return await api.runJob("generate", params, { onProgress });
    } catch (err) {
      // The free GPU limits each IP address, and the server's shared IP runs out first. The
      // same Space then runs from this browser on the visitor's own allowance.
      if (!/hfspace|space error|quota|providers failed/i.test(err.message)) throw err;
      return api.generateInBrowser(params, onProgress);
    }
  },

  /**
   * One prompt to a full song: the backend writes lyrics, then renders vocals + music.
   * @returns {Promise<{title, lyrics, output_file_id, output_url, ...}>}
   */
  generateSong(params, onProgress) {
    return api.runJob("song", params, { onProgress });
  },

  /**
   * Voice-to-beat: a hummed melody or beatboxed groove (an uploaded file id) becomes a beat.
   * @param {{file_id, instrument, genre, bpm, mode?: "ai"|"sketch", input_type?: "auto"|"melodic"|"percussive"}} params
   * @returns {Promise<{output_url, midi_url, title, duration, bpm, key, input_type, mode, notes, hits, warnings}>}
   */
  voiceToBeat(params, onProgress) {
    return api.runJob("voice_to_beat", params, { onProgress });
  },

  /**
   * Style transfer: re-render a section of a library track in another style.
   * @param {{file_id, style, intensity?: number, start_s?: number, duration?: number, mode?: "ai"|"studio"}} params
   * @returns {Promise<{output_url, original_url, title, style, intensity, bpm, key, duration, mode, provider, warnings}>}
   */
  styleTransfer(params, onProgress) {
    return api.runJob("style_transfer", params, { onProgress });
  },

  /**
   * Remix: keep the vocal, replace the music with a new genre instrumental.
   * @param {{file_id, genre, tempo_match?: boolean, start_s?: number, duration?: number, mode?: "ai"|"studio"}} params
   * @returns {Promise<{output_url, vocals_url, instrumental_url, title, bpm, original_bpm, tempo_matched, key, duration, mode, separation, warnings}>}
   */
  remix(params, onProgress) {
    return api.runJob("remix", params, { onProgress });
  },

  // ─── Voice Studio (F10-F12) ───────────────────────────────────────────────

  /** Public download URL for any stored file id. */
  fileUrl(fileId) {
    return `${API_BASE}/v1/files/${fileId}/download`;
  },

  /** @returns {Promise<Array<{voice_id, name, status, challenge, consent_verified, reference_seconds, reference_url, stats, samples}>>} */
  async listVoices() {
    const res = await apiFetch(`/v1/voices`);
    if (!res.ok) throw new Error("Could not load your voices");
    return res.json();
  },

  createVoice(name) {
    return postJSON("/v1/voices", { name }, "Could not create the voice");
  },

  async deleteVoice(voiceId) {
    const res = await apiFetch(`/v1/voices/${voiceId}`, { method: "DELETE" });
    if (!res.ok && res.status !== 404) throw new Error("Could not delete the voice");
  },

  renewChallenge(voiceId) {
    return postJSON(`/v1/voices/${voiceId}/challenge`, {}, "Could not get a new phrase");
  },

  /**
   * Send the spoken consent phrase. Resolves {voice, check: {verified, ratio, missing_codes, transcript}}.
   */
  async submitConsent(voiceId, blob, filename = "consent.webm") {
    const form = new FormData();
    form.append("file", blob, filename);
    const res = await apiFetch(`/v1/voices/${voiceId}/consent`, { method: "POST", body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || "Consent check failed");
    return body;
  },

  /**
   * Add a singing take. Resolves {voice, quality} when accepted; a rejected take throws an
   * Error with `.quality` (the full report: verdict, score, snr_db, issues, ...).
   */
  async addVoiceSample(voiceId, blob, filename = "take.webm") {
    const form = new FormData();
    form.append("file", blob, filename);
    const res = await apiFetch(`/v1/voices/${voiceId}/samples`, { method: "POST", body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(body.detail || "This take couldn't be used");
      err.quality = body.quality;
      throw err;
    }
    return body;
  },

  /** The clip the voice engine clones from, as an object URL (the endpoint is owner-only). */
  async voiceReferenceUrl(voiceId) {
    const res = await apiFetch(`/v1/voices/${voiceId}/reference`);
    if (!res.ok) throw new Error("Could not load the reference clip");
    return URL.createObjectURL(await res.blob());
  },

  /** @returns {Promise<{renders, rated, average_rating, rating_trend, best_arm, arms, history, tags, suggestions}>} */
  async voiceInsights(voiceId) {
    const res = await apiFetch(`/v1/voices/${voiceId}/insights`);
    if (!res.ok) throw new Error("Could not load insights");
    return res.json();
  },

  /** Rate a render 1-5 with optional tags; the voice agent learns from it. */
  rateRender(renderId, rating, tags = []) {
    return postJSON(`/v1/renders/${renderId}/feedback`, { rating, tags }, "Could not save the rating");
  },

  /** Song search (Deezer / iTunes). @returns {Promise<Array<{id, title, artist, album, cover_url, duration_s, preview_url}>>} */
  async searchSongs(q, limit = 8, signal) {
    const res = await apiFetch(`/v1/songs/search?q=${encodeURIComponent(q)}&limit=${limit}`, { signal });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Search failed");
    }
    return res.json();
  },

  /** Which features this API has enabled (from /health), fetched once per page load. */
  capabilities() {
    capabilitiesPromise ??= apiFetch("/health")
      .then((res) => (res.ok ? res.json() : {}))
      .then((body) => body.capabilities || {})
      .catch(() => ({}));
    return capabilitiesPromise;
  },

  /**
   * Find the picked song's full-length audio and add it to the library (server permitting).
   * @returns {Promise<{file_id, filename, duration, bitrate_kbps, source: {title, artist, album}}>}
   */
  fullSong(song) {
    return postJSON("/v1/songs/full",
      { title: song.title, artist: song.artist || "", duration_s: song.duration_s || null },
      "Could not get the full song");
  },

  /**
   * Add a search result's ~30 s preview to the library (quick test before the full song).
   * @returns {Promise<{file_id, filename, duration, deduplicated, message}>}
   */
  importPreview(song) {
    return postJSON("/v1/songs/preview",
      { preview_url: song.preview_url, title: song.title || "", artist: song.artist || "" },
      "Could not import the preview");
  },

  /** AI cover: a section of an uploaded song, sung in the user's voice. */
  cover(params, onProgress) {
    return api.runJob("cover", params, { onProgress });
  },

  /** Sing My Song: a new AI song, sung in the user's voice. */
  voiceSong(params, onProgress) {
    return api.runJob("voice_song", params, { onProgress });
  },

  /**
   * Upload an audio file.
   * @param {File} file
   * @returns {Promise<{file_id, filename, duration, message}>}
   */
  async uploadFile(file) {
    const form = new FormData();
    form.append("file", file);
    const res = await apiFetch(`/upload`, { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Upload failed");
    }
    return res.json();
  },

  /** This browser's uploaded tracks, newest first. */
  async listFiles() {
    const res = await apiFetch(`/v1/files`);
    if (!res.ok) throw new Error("Could not load your library");
    return res.json();
  },

  /**
   * Analyze an uploaded file (BPM + beat detection).
   * @param {string} fileId
   * @returns {Promise<{file_id, bpm, beat_times, duration, sample_rate, message}>}
   */
  async analyzeFile(fileId) {
    const res = await apiFetch(`/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_id: fileId }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Analysis failed");
    }
    return res.json();
  },

  /**
   * Generate a beat-synchronized DJ mix from two tracks.
   * Supports advanced DJ mixing controls.
   * @param {string} fileIdA
   * @param {string} fileIdB
   * @param {number} crossfadeDuration
   * @param {object} options - { bassBoost, brightness, vocalBoost, panA, panB, eqTransition }
   * @returns {Promise<{output_file_id, duration, bpm_a, bpm_b, target_bpm, message}>}
   */
  mixTracks(fileIdA, fileIdB, crossfadeDuration = 8.0, options = {}, onProgress) {
    // A background job, polled: a mix takes a minute or more on the free server, longer than
    // a single request may stay open (that dropped connection showed as "Failed to fetch").
    return api.runJob("mix", {
      file_id_a: fileIdA,
      file_id_b: fileIdB,
      crossfade_duration: crossfadeDuration,
      bass_boost: options.bassBoost || 0.0,
      brightness: options.brightness || 0.0,
      vocal_boost: options.vocalBoost || 0.0,
      pan_a: options.panA || 0.0,
      pan_b: options.panB || 0.0,
      eq_transition: options.eqTransition !== false,
    }, { onProgress });
  },

  /**
   * Generate a synthesised drum beat from a text prompt.
   * @param {string} prompt
   * @param {number} bars
   * @returns {Promise<{output_file_id, genre, bpm, bars, complexity, description, duration, pattern}>}
   */
  async generateBeat(prompt, bars = 4) {
    const res = await apiFetch(`/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, bars }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Beat generation failed");
    }
    return res.json();
  },

  /**
   * Get the download URL for a mixed output file.
   * @param {string} fileId
   * @returns {string}
   */
  getOutputUrl(fileId) {
    return `${API_BASE}/output/${fileId}`;
  },

  /**
   * AI Beat Generation (legacy synchronous route; prefer generateMusic).
   * Calls /generate-ai, which runs ACE-Step 1.5 on a hosted GPU.
   * @param {string} prompt
   * @param {string} lyrics - optional lyrics
   * @param {number} duration - seconds (5-300)
   * @returns {Promise<{output_file_id, prompt, duration, model, sample_rate, message}>}
   */
  async generateBeatAI(prompt, lyrics = "", duration = 60) {
    const res = await apiFetch(`/generate-ai`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, lyrics, duration }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "AI beat generation failed");
    }
    return res.json();
  },

  /**
   * Get the download URL for an AI-generated beat.
   * @param {string} fileId
   * @returns {string}
   */
  getBeatOutputUrl(fileId) {
    return `${API_BASE}/output/${fileId}`;
  },
};
