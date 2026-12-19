import { useCallback, useEffect, useRef, useState } from "react";
import { Mic, Square, Upload, Trash2 } from "lucide-react";

const EXT = { "audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/mpeg": "mp3", "audio/wav": "wav" };

function pickMimeType() {
  if (typeof MediaRecorder === "undefined") return "";
  return ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]
    .find((t) => MediaRecorder.isTypeSupported(t)) || "";
}

function fmt(s) {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

/**
 * Microphone recorder with a live waveform and level meter, plus an upload fallback.
 * Calls onTake({blob, url, name}) when a recording or file is ready, onTake(null) when cleared.
 * Raw input (no noise suppression): the voice engine needs the real timbre.
 */
export default function Recorder({ maxSeconds = 30, minSeconds = 0, onTake, disabled = false, name = "take" }) {
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [take, setTake] = useState(null);
  const [level, setLevel] = useState(0);
  const [micError, setMicError] = useState("");

  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const canvasRef = useRef(null);
  const frameRef = useRef(null);
  const audioCtxRef = useRef(null);
  const timerRef = useRef(null);
  const fileRef = useRef(null);
  const onTakeRef = useRef(onTake);
  useEffect(() => { onTakeRef.current = onTake; }, [onTake]);

  const cleanup = useCallback(() => {
    cancelAnimationFrame(frameRef.current);
    clearInterval(timerRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    audioCtxRef.current?.close().catch(() => {});
    audioCtxRef.current = null;
  }, []);

  useEffect(() => cleanup, [cleanup]);
  useEffect(() => () => { if (take?.url) URL.revokeObjectURL(take.url); }, [take]);

  const publish = (next) => {
    setTake(next);
    onTakeRef.current?.(next);
  };

  const draw = (analyser) => {
    const data = new Uint8Array(analyser.fftSize);
    const loop = () => {
      analyser.getByteTimeDomainData(data);
      let peak = 0;
      for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i] / 128 - 1));
      setLevel(peak);
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.strokeStyle = peak > 0.97 ? "#FFB300" : "#E53935";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        const step = data.length / canvas.width;
        for (let x = 0; x < canvas.width; x++) {
          const v = data[Math.floor(x * step)] / 128 - 1;
          const y = canvas.height / 2 + v * canvas.height * 0.9;
          if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      frameRef.current = requestAnimationFrame(loop);
    };
    loop();
  };

  const stop = () => {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
    setRecording(false);
  };

  const start = async () => {
    setMicError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      streamRef.current = stream;
      const mimeType = pickMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => { if (e.data.size) chunksRef.current.push(e.data); };
      recorder.onstop = () => {
        const type = (recorder.mimeType || mimeType || "audio/webm").split(";")[0];
        const blob = new Blob(chunksRef.current, { type });
        publish({ blob, url: URL.createObjectURL(blob), name: `${name}.${EXT[type] || "webm"}` });
        setLevel(0);
        cleanup();
      };
      recorderRef.current = recorder;

      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      audioCtxRef.current = audioCtx;
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      audioCtx.createMediaStreamSource(stream).connect(analyser);

      recorder.start();
      publish(null);
      setRecording(true);
      setElapsed(0);
      const started = Date.now();
      timerRef.current = setInterval(() => {
        const s = (Date.now() - started) / 1000;
        setElapsed(s);
        if (s >= maxSeconds) stop();
      }, 100);
      requestAnimationFrame(() => draw(analyser));
    } catch (err) {
      cleanup();
      setMicError(err?.name === "NotAllowedError"
        ? "Microphone permission is needed. Allow it in the address bar, or upload a recording."
        : "No microphone found. You can upload a recording instead.");
    }
  };

  const onPick = (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) publish({ blob: file, url: URL.createObjectURL(file), name: file.name });
  };

  const tooShort = recording && elapsed < minSeconds;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div style={{
        position: "relative", height: 84, borderRadius: "var(--radius-md)", overflow: "hidden",
        background: "rgba(0,0,0,0.35)", border: `1px solid ${recording ? "rgba(229,57,53,0.45)" : "var(--border-color)"}`,
      }}>
        {recording ? (
          <canvas ref={canvasRef} width={600} height={84} style={{ width: "100%", height: "100%" }} />
        ) : take ? (
          <div style={{ height: "100%", display: "flex", alignItems: "center", gap: 10, padding: "0 12px" }}>
            <audio src={take.url} controls style={{ flex: 1, height: 36 }} />
            <button className="btn btn-ghost btn-sm" onClick={() => publish(null)} aria-label="Discard take">
              <Trash2 size={14} />
            </button>
          </div>
        ) : (
          <div style={{ height: "100%", display: "flex", alignItems: "center", justifyContent: "center", color: "var(--text-dim)", fontSize: "0.8rem" }}>
            Press record, or upload a clip
          </div>
        )}
        {recording && (
          <span className="mono" style={{ position: "absolute", top: 8, right: 10, fontSize: "0.75rem", color: tooShort ? "var(--text-dim)" : "var(--accent-primary)" }}>
            ● {fmt(elapsed)} / {fmt(maxSeconds)}
          </span>
        )}
      </div>

      {recording && (
        <div style={{ height: 4, background: "rgba(255,255,255,0.06)", borderRadius: 2, overflow: "hidden" }} title="Input level">
          <div style={{
            width: `${Math.min(100, level * 100)}%`, height: "100%", transition: "width 0.08s linear",
            background: level > 0.97 ? "#FFB300" : level < 0.1 ? "rgba(255,255,255,0.3)" : "var(--accent-gradient)",
          }} />
        </div>
      )}
      {recording && level > 0.97 && (
        <p style={{ fontSize: "0.72rem", color: "#FFB300" }}>Too loud: move back from the mic a little.</p>
      )}

      <div style={{ display: "flex", gap: 10 }}>
        {recording ? (
          <button className="btn btn-primary" onClick={stop} disabled={tooShort} style={{ flex: 1 }}>
            <Square size={14} /> {tooShort ? `Keep going (${Math.ceil(minSeconds - elapsed)} s)` : "Stop"}
          </button>
        ) : (
          <button className="btn btn-primary" onClick={start} disabled={disabled} style={{ flex: 1 }}>
            <Mic size={14} /> {take ? "Record again" : "Record"}
          </button>
        )}
        <button className="btn btn-secondary" onClick={() => fileRef.current?.click()} disabled={disabled || recording}>
          <Upload size={14} /> Upload
        </button>
        <input ref={fileRef} type="file" accept="audio/*" onChange={onPick} hidden />
      </div>
      {micError && <p style={{ fontSize: "0.75rem", color: "var(--warning)" }}>{micError}</p>}
    </div>
  );
}
