/**
 * On-device beat generation: MusicGen-small running in the visitor's browser with
 * transformers.js (WebGPU when available, otherwise WebAssembly). No server and no GPU quota,
 * so it works when every hosted generator is busy. The model downloads once (~500 MB) and the
 * browser caches it; the library itself loads from a CDN only when this is first used.
 */

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2";

// Swapped for AutoMix's Kaggle fine-tune once it is published.
export const ON_DEVICE_MODEL = {
  id: "Xenova/musicgen-small",
  // 8-bit text encoder, 4-bit decoder, full-precision audio decoder (quantising EnCodec
  // audibly hurts the sound): about 500 MB in all.
  dtype: { text_encoder: "q8", decoder_model_merged: "q4", encodec_decode: "fp32" },
  downloadMb: 506,
};

const TOKENS_PER_SECOND = 50; // MusicGen's EnCodec frame rate

let loaded = null; // { key, tokenizer, model }

/** navigator.gpu can exist with no usable adapter (many Windows laptops): ask for one. */
async function hasWebGpu() {
  try {
    return Boolean(await navigator.gpu?.requestAdapter());
  } catch {
    return false;
  }
}

async function load(spec, onProgress) {
  const key = `${spec.id}|${JSON.stringify(spec.dtype)}`;
  if (loaded?.key === key) return loaded;
  const lib = await import(/* @vite-ignore */ TRANSFORMERS_URL);
  const files = {};
  const progress_callback = (p) => {
    if (p.status !== "progress" || !p.total) return;
    files[p.file] = { loaded: p.loaded, total: p.total };
    const all = Object.values(files);
    const done = all.reduce((s, f) => s + f.loaded, 0);
    const total = all.reduce((s, f) => s + f.total, 0);
    onProgress?.({ stage: `downloading the model (once): ${Math.round(done / 2 ** 20)} MB`,
      progress: 0.05 + 0.6 * (done / total) });
  };
  const device = (await hasWebGpu()) ? "webgpu" : "wasm";
  const tokenizer = await lib.AutoTokenizer.from_pretrained(spec.id, { progress_callback });
  const model = await lib.MusicgenForConditionalGeneration.from_pretrained(spec.id, {
    dtype: spec.dtype, device, progress_callback,
  });
  loaded = { key, tokenizer, model };
  return loaded;
}

/**
 * Generate an instrumental clip on this device.
 * @returns {Promise<Blob>} a WAV file
 */
export async function generateOnDevice(prompt, seconds = 10, onProgress, spec = ON_DEVICE_MODEL) {
  const { tokenizer, model } = await load(spec, onProgress);
  onProgress?.({ stage: "composing on your device (this can take a minute or two)",
    progress: 0.7 });
  const inputs = tokenizer(prompt);
  const audio = await model.generate({
    ...inputs,
    max_new_tokens: Math.round(Math.min(Math.max(seconds, 4), 30) * TOKENS_PER_SECOND),
    do_sample: true,
    guidance_scale: 3,
  });
  return toWav(audio.data, model.config.audio_encoder.sampling_rate);
}

/** Mono float samples -> 16-bit PCM WAV, peak-normalised to -1 dBFS. */
function toWav(samples, rate) {
  let peak = 0;
  for (const v of samples) peak = Math.max(peak, Math.abs(v));
  const gain = peak > 1e-4 ? 0.89 / peak : 1;
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const text = (at, str) => [...str].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i] * gain));
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
