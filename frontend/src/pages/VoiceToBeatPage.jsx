import { useState, useRef, useEffect, useCallback } from "react";
import WaveSurfer from "wavesurfer.js";
import {
  Mic, Square, Sparkles, Play, Pause, Download, Trash2, Upload, FileAudio, Music2, Zap, AlertTriangle,
} from "lucide-react";
import { api } from "../api";

const MAX_SECONDS = 30;

const INSTRUMENTS = [
  { id: "synth", label: "Synth Bass" },
  { id: "piano", label: "Grand Piano" },
  { id: "drums", label: "808 Drums Only" },
  { id: "ambient", label: "Ambient Pad" },
];

const INPUT_TYPES = [
  { id: "auto", label: "Auto-detect" },
  { id: "melodic", label: "Hum / Whistle" },
  { id: "percussive", label: "Beatbox" },
];

const labelStyle = {
  fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700,
  textTransform: "uppercase", display: "block", marginBottom: 8,
};

function StepBadge({ n }) {
  return (
    <span style={{
      width: 24, height: 24, borderRadius: "50%",
      backgroundColor: "rgba(255,0,48,0.15)", color: "var(--accent-primary)",
      display: "flex", alignItems: "center", justifyContent: "center",
      fontSize: "0.8rem", fontWeight: 700,
    }}>{n}</span>
  );
}

function pickMimeType() {
  const types = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  return types.find((t) => window.MediaRecorder?.isTypeSupported?.(t)) || "";
}

const EXT = { "audio/webm": "webm", "audio/mp4": "m4a", "audio/ogg": "ogg", "audio/wav": "wav" };

// ─── Result player ──────────────────────────────────────────────────────────

function ResultPlayer({ url }) {
  const ref = useRef(null);
  const wsRef = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    if (!ref.current) return undefined;
    const ws = WaveSurfer.create({
      container: ref.current,
      waveColor: "rgba(229, 57, 53, 0.35)",
      progressColor: "rgba(229, 57, 53, 0.95)",
      cursorColor: "rgba(255, 255, 255, 0.6)",
      barWidth: 3, barGap: 2, barRadius: 3, height: 80, normalize: true,
    });
    ws.load(url);
    ws.on("ready", () => setReady(true));
    ws.on("play", () => setPlaying(true));
    ws.on("pause", () => setPlaying(false));
    ws.on("finish", () => setPlaying(false));
    wsRef.current = ws;
    return () => { ws.destroy(); wsRef.current = null; setReady(false); setPlaying(false); };
  }, [url]);

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
      <button
        onClick={() => wsRef.current?.playPause()}
        disabled={!ready}
        aria-label={playing ? "Pause" : "Play"}
        style={{
          width: 52, height: 52, borderRadius: "50%", flexShrink: 0, cursor: ready ? "pointer" : "wait",
          backgroundColor: "rgba(255, 0, 48, 0.12)", border: "1px solid rgba(229,57,53,0.35)",
          display: "flex", alignItems: "center", justifyContent: "center",
        }}
      >
        {playing ? <Pause size={20} color="var(--accent-primary)" />
          : <Play size={20} color="var(--accent-primary)" style={{ marginLeft: 3 }} />}
      </button>
      <div ref={ref} style={{ flex: 1, minWidth: 0, borderRadius: "var(--radius-md)", overflow: "hidden" }} />
    </div>
  );
}

// ─── Piano roll of what we heard ────────────────────────────────────────────

function NoteRoll({ notes }) {
  if (!notes?.length) return null;
  const end = Math.max(...notes.map((n) => n.step + n.steps));
  const lo = Math.min(...notes.map((n) => n.midi));
  const hi = Math.max(...notes.map((n) => n.midi));
  const rows = Math.max(1, hi - lo + 1);
  return (
    <div>
      <span style={labelStyle}>What we heard</span>
      <div style={{
        position: "relative", height: Math.min(140, 14 * rows + 16), borderRadius: "var(--radius-md)",
        background: "repeating-linear-gradient(90deg, rgba(255,255,255,0.04) 0 1px, transparent 1px calc(100% / " + Math.ceil(end / 4) + "))",
        border: "1px solid var(--border-color)", overflow: "hidden",
      }}>
        {notes.map((n, i) => (
          <div
            key={i}
            title={`${n.note}`}
            style={{
              position: "absolute",
              left: `${(n.step / end) * 100}%`,
              width: `calc(${(n.steps / end) * 100}% - 2px)`,
              top: `${8 + ((hi - n.midi) / rows) * (Math.min(140, 14 * rows + 16) - 16)}px`,
              height: 10, borderRadius: 3,
              background: "linear-gradient(90deg, #E53935, #ff8a80)",
              boxShadow: "0 0 8px rgba(229,57,53,0.4)",
            }}
          />
        ))}
      </div>
      <p className="mono" style={{ fontSize: "0.72rem", color: "var(--text-dim)", marginTop: 6 }}>
        {notes.slice(0, 16).map((n) => n.note).join(" · ")}{notes.length > 16 ? " …" : ""}
      </p>
    </div>
  );
}

export default function VoiceToBeatPage() {
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [take, setTake] = useState(null); // { blob, url, name }
  const [micError, setMicError] = useState("");
  const [instrument, setInstrument] = useState("synth");
  const [genre, setGenre] = useState("trap");
  const [bpm, setBpm] = useState(120);
  const [mode, setMode] = useState("ai");
  const [inputType, setInputType] = useState("auto");
  const [generating, setGenerating] = useState(false);
  const [stage, setStage] = useState("");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const canvasRef = useRef(null);
  const frameRef = useRef(null);
  const audioCtxRef = useRef(null);
  const timerRef = useRef(null);
  const fileInputRef = useRef(null);

  const cleanupStream = useCallback(() => {
    cancelAnimationFrame(frameRef.current);
    clearInterval(timerRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    audioCtxRef.current?.close().catch(() => {});
    audioCtxRef.current = null;
  }, []);

  useEffect(() => cleanupStream, [cleanupStream]);
  useEffect(() => () => { if (take?.url) URL.revokeObjectURL(take.url); }, [take]);

  // Live input meter: draws the real microphone waveform.
  const drawLevels = (analyser) => {
    const data = new Uint8Array(analyser.fftSize);
    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas) { // not mounted yet: React commits the recording view on the next frame
        frameRef.current = requestAnimationFrame(draw);
        return;
      }
      const ctx = canvas.getContext("2d");
      analyser.getByteTimeDomainData(data);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "#E53935";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      const step = data.length / canvas.width;
      for (let x = 0; x < canvas.width; x++) {
        const v = data[Math.floor(x * step)] / 128 - 1;
        const y = canvas.height / 2 + v * canvas.height * 0.9;
        if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      frameRef.current = requestAnimationFrame(draw);
    };
    draw();
  };

  const stopRecording = () => {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
    setRecording(false);
  };

  const startRecording = async () => {
    setMicError("");
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true },
      });
      streamRef.current = stream;
      const mimeType = pickMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => { if (e.data.size) chunksRef.current.push(e.data); };
      recorder.onstop = () => {
        const type = (recorder.mimeType || mimeType || "audio/webm").split(";")[0];
        const blob = new Blob(chunksRef.current, { type });
        setTake({ blob, url: URL.createObjectURL(blob), name: `idea.${EXT[type] || "webm"}` });
        cleanupStream();
      };
      recorderRef.current = recorder;

      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      audioCtxRef.current = audioCtx;
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      audioCtx.createMediaStreamSource(stream).connect(analyser);

      recorder.start();
      setRecording(true);
      setTake(null);
      setResult(null);
      setElapsed(0);
      const started = Date.now();
      timerRef.current = setInterval(() => {
        const s = (Date.now() - started) / 1000;
        setElapsed(s);
        if (s >= MAX_SECONDS) stopRecording();
      }, 100);
      requestAnimationFrame(() => drawLevels(analyser));
    } catch (err) {
      cleanupStream();
      setMicError(
        err?.name === "NotAllowedError"
          ? "Microphone permission is needed. Allow it in your browser's address bar, or upload a recording instead."
          : "No microphone found. You can upload a recording instead."
      );
    }
  };

  const onPickFile = (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setTake({ blob: file, url: URL.createObjectURL(file), name: file.name });
    setResult(null);
    setError("");
  };

  const handleGenerate = async () => {
    if (!take) return;
    setGenerating(true);
    setError("");
    setResult(null);
    setStage("uploading your idea");
    setProgress(0.02);
    try {
      const file = take.blob instanceof File ? take.blob : new File([take.blob], take.name, { type: take.blob.type });
      const uploaded = await api.uploadFile(file);
      const out = await api.voiceToBeat(
        { file_id: uploaded.file_id, instrument, genre, bpm, mode, input_type: inputType },
        (job) => {
          if (job.stage) setStage(job.stage);
          if (typeof job.progress === "number") setProgress(job.progress);
        },
      );
      setResult(out);
    } catch (err) {
      setError(err.message || "Something went wrong. Please try again.");
    } finally {
      setGenerating(false);
    }
  };

  const seconds = Math.min(MAX_SECONDS, elapsed);

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>
          Voice-To-<span className="gradient-text">Beat</span> Engine
        </h2>
        <p>
          Hum a melody, whistle a hook or beatbox a groove. We transcribe it to notes, fit it to your tempo and key, and build a full beat around it, with a MIDI file of your idea.
        </p>
      </div>

      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        gap: 24,
        alignItems: "start",
      }}>
        {/* Step 1: Input Audio */}
        <div className="card" style={{ padding: 24 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 20 }}>
            <StepBadge n={1} />
            <h3 style={{ fontSize: "1.05rem", fontWeight: 700 }}>Record or Input Vocal Sketch</h3>
          </div>

          <div style={{
            background: "rgba(0,0,0,0.4)",
            border: `1px solid ${recording ? "rgba(229,57,53,0.45)" : "var(--border-color)"}`,
            borderRadius: "var(--radius-md)",
            height: 180,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            padding: 16,
            marginBottom: 16,
            position: "relative",
            transition: "border-color 0.3s",
          }}>
            {recording ? (
              <>
                <canvas ref={canvasRef} width={560} height={90} style={{ width: "100%", height: 90 }} />
                <span style={{ fontSize: "0.75rem", color: "var(--accent-primary)", marginTop: 12, fontWeight: 600, letterSpacing: "0.05em" }}>
                  ● RECORDING {seconds.toFixed(1)}s / {MAX_SECONDS}s
                </span>
                <div style={{ position: "absolute", left: 0, bottom: 0, height: 3, width: `${(seconds / MAX_SECONDS) * 100}%`, background: "var(--accent-primary)", transition: "width 0.1s linear" }} />
              </>
            ) : take ? (
              <div style={{ textAlign: "center", width: "100%" }}>
                <div style={{
                  width: 50, height: 50, borderRadius: "50%",
                  backgroundColor: "rgba(255,255,255,0.05)",
                  display: "flex", alignItems: "center", justifyContent: "center",
                  margin: "0 auto 12px",
                }}>
                  <FileAudio size={24} color="var(--accent-secondary)" />
                </div>
                <p style={{ fontSize: "0.85rem", fontWeight: 600, color: "var(--text-primary)" }}>Vocal sketch ready</p>
                <audio src={take.url} controls style={{ width: "100%", height: 32, marginTop: 10 }} />
              </div>
            ) : (
              <div style={{ textAlign: "center" }}>
                <Mic size={26} color="var(--text-dim)" style={{ marginBottom: 10 }} />
                <p style={{ fontSize: "0.88rem", color: "var(--text-secondary)" }}>No audio captured yet.</p>
                <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>
                  Record up to {MAX_SECONDS} seconds. Hum clearly, one note at a time.
                </p>
              </div>
            )}
          </div>

          {micError && (
            <p style={{ fontSize: "0.78rem", color: "var(--warning)", marginBottom: 12, display: "flex", gap: 8 }}>
              <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 2 }} /> {micError}
            </p>
          )}

          <div style={{ display: "flex", gap: 12 }}>
            {recording ? (
              <button className="btn btn-primary" onClick={stopRecording} style={{ flex: 1, backgroundColor: "var(--accent-primary)" }}>
                <Square size={16} /> Stop Recording
              </button>
            ) : (
              <button className="btn btn-secondary" onClick={startRecording} disabled={generating} style={{ flex: 1 }}>
                <Mic size={16} color="var(--accent-primary)" /> {take ? "Record Again" : "Record Sketch"}
              </button>
            )}
            <button className="btn btn-ghost" onClick={() => fileInputRef.current?.click()} disabled={recording || generating} title="Upload a recording">
              <Upload size={16} />
            </button>
            <input ref={fileInputRef} type="file" accept="audio/*" hidden onChange={onPickFile} />
            {take && !recording && (
              <button className="btn btn-ghost" onClick={() => { setTake(null); setResult(null); }} disabled={generating} style={{ color: "var(--error)" }} title="Discard">
                <Trash2 size={16} />
              </button>
            )}
          </div>

          <div style={{ marginTop: 20 }}>
            <span style={labelStyle}>What are you recording?</span>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
              {INPUT_TYPES.map((t) => (
                <button
                  key={t.id}
                  className={`btn ${inputType === t.id ? "btn-primary" : "btn-secondary"}`}
                  onClick={() => setInputType(t.id)}
                  style={{ fontSize: "0.78rem", padding: "8px 10px" }}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Step 2: Synthesis Config */}
        <div className="card" style={{ padding: 24 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 20 }}>
            <StepBadge n={2} />
            <h3 style={{ fontSize: "1.05rem", fontWeight: 700 }}>Orchestral & Synthesis Options</h3>
          </div>

          <div style={{ marginBottom: 16 }}>
            <span style={labelStyle}>Orchestral Instrument</span>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              {INSTRUMENTS.map((inst) => (
                <button
                  key={inst.id}
                  className={`btn ${instrument === inst.id ? "btn-primary" : "btn-secondary"}`}
                  onClick={() => setInstrument(inst.id)}
                  style={{ fontSize: "0.8rem", padding: "8px 12px" }}
                >
                  {inst.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ marginBottom: 16 }}>
            <label htmlFor="v2b-genre" style={labelStyle}>Target Genre Aesthetics</label>
            <select
              id="v2b-genre"
              value={genre}
              onChange={(e) => setGenre(e.target.value)}
              style={{
                width: "100%",
                padding: "10px 14px",
                backgroundColor: "var(--bg-secondary)",
                border: "1px solid var(--border-color)",
                borderRadius: "var(--radius-md)",
                color: "var(--text-primary)",
                fontFamily: "var(--font-sans)",
                fontSize: "0.85rem",
              }}
            >
              <option value="trap">Dark Trap / Hip Hop</option>
              <option value="lofi">Chill Lo-Fi Hip Hop</option>
              <option value="synthwave">80s Retro Synthwave</option>
              <option value="techno">Underground Techno</option>
            </select>
          </div>

          <div style={{ marginBottom: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <label htmlFor="v2b-bpm" style={{ ...labelStyle, marginBottom: 0 }}>Tempo (BPM)</label>
              <span className="mono" style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--accent-primary)" }}>{bpm} BPM</span>
            </div>
            <input
              id="v2b-bpm"
              type="range"
              min={70}
              max={160}
              value={bpm}
              onChange={(e) => setBpm(Number(e.target.value))}
              style={{ width: "100%", accentColor: "var(--accent-primary)", height: 4, borderRadius: 2 }}
            />
          </div>

          <div style={{ marginBottom: 20 }}>
            <span style={labelStyle}>Production</span>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              {[
                { id: "ai", icon: Sparkles, label: "AI Production", hint: "Full AI backing, about a minute" },
                { id: "sketch", icon: Zap, label: "Instant Sketch", hint: "Studio synths, a few seconds" },
              ].map(({ id, icon: Icon, label, hint }) => (
                <button
                  key={id}
                  onClick={() => setMode(id)}
                  className={`btn ${mode === id ? "btn-primary" : "btn-secondary"}`}
                  style={{ flexDirection: "column", alignItems: "flex-start", gap: 2, padding: "10px 12px", textAlign: "left" }}
                >
                  <span style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.8rem" }}><Icon size={14} /> {label}</span>
                  <span style={{ fontSize: "0.68rem", opacity: 0.7, fontWeight: 400 }}>{hint}</span>
                </button>
              ))}
            </div>
          </div>

          <button
            className="btn btn-primary"
            disabled={!take || generating || recording}
            onClick={handleGenerate}
            style={{ width: "100%" }}
          >
            <Sparkles size={16} />
            {generating ? "Building your beat..." : "Synthesize Orchestrated Beat"}
          </button>
          {error && (
            <p style={{ fontSize: "0.8rem", color: "var(--error)", marginTop: 12 }}>{error}</p>
          )}
        </div>
      </div>

      {/* Result Section */}
      {(generating || result) && (
        <div className="card" style={{ marginTop: 24, padding: 24, border: "1px solid rgba(255, 0, 48, 0.2)" }}>
          <h3 className="section-label" style={{ marginBottom: 16 }}>Synthesizer Result</h3>

          {generating ? (
            <div style={{ textAlign: "center", padding: "20px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.88rem", fontWeight: 600, textTransform: "capitalize" }}>{stage || "Working..."}</p>
              <div style={{ maxWidth: 360, height: 4, margin: "14px auto 0", background: "var(--bg-secondary)", borderRadius: 2, overflow: "hidden" }}>
                <div style={{ width: `${Math.round(progress * 100)}%`, height: "100%", background: "var(--accent-gradient)", transition: "width 0.4s ease" }} />
              </div>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 8 }}>
                {mode === "ai" ? "AI production can take up to a minute." : "Rendering instruments..."}
              </p>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 16, flexWrap: "wrap" }}>
                <div>
                  <p style={{ fontSize: "0.95rem", fontWeight: 700 }}>{result.title}</p>
                  <p style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 4 }}>
                    {Math.round(result.bpm)} BPM • {result.key} • {result.genre.toUpperCase()} •{" "}
                    {result.input_type === "melodic" ? `${result.notes.length} notes hummed` : `${result.hits} hits beatboxed`} •{" "}
                    {result.mode === "ai" ? "AI production" : "Studio sketch"}
                  </p>
                </div>
                <div style={{ display: "flex", gap: 10 }}>
                  <a className="btn btn-secondary btn-sm" href={result.output_url} download>
                    <Download size={14} /> Download Audio
                  </a>
                  <a className="btn btn-secondary btn-sm" href={result.midi_url} download>
                    <Music2 size={14} /> Download MIDI
                  </a>
                </div>
              </div>

              <ResultPlayer url={result.output_url} />

              {result.warnings?.length > 0 && (
                <p style={{ fontSize: "0.78rem", color: "var(--warning)", display: "flex", gap: 8 }}>
                  <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 2 }} /> {result.warnings.join(" ")}
                </p>
              )}

              <NoteRoll notes={result.notes} />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
