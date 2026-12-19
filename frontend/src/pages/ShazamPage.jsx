import { useState, useRef, useEffect } from "react";
import { Mic, MicOff, Music, ExternalLink, Search, Loader, MonitorSpeaker } from "lucide-react";

import { apiFetch } from "../api";

const RECORD_MS = 11000; // the server uses the best 10 s of it
const QUIET_RMS = 0.006; // below this the mic barely heard anything

// Call-style processing (echo cancellation, noise suppression, auto gain) is made for voices:
// it erases music played by this device and treats songs as noise. Shazam needs the raw signal.
const RAW_AUDIO = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };

function pickMime() {
  if (typeof MediaRecorder === "undefined") return null;
  for (const type of ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"]) {
    if (MediaRecorder.isTypeSupported?.(type)) return type;
  }
  return "";
}

const canCaptureTab = typeof navigator !== "undefined" && !!navigator.mediaDevices?.getDisplayMedia;

export default function ShazamPage() {
  const [listening, setListening] = useState(false);
  const [identifying, setIdentifying] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [status, setStatus] = useState("");
  const [timer, setTimer] = useState(0);
  const [level, setLevel] = useState(0);
  const [source, setSource] = useState("mic");

  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);
  const meterRef = useRef(null);
  const loudestRef = useRef(0);

  useEffect(() => () => { stopTimer(); stopMeter(); mediaRecorderRef.current?.stream?.getTracks().forEach((t) => t.stop()); }, []);

  function startTimer() {
    setTimer(0);
    timerRef.current = setInterval(function() {
      setTimer(function(prev) { return prev + 1; });
    }, 1000);
  }

  function stopTimer() {
    if (timerRef.current) clearInterval(timerRef.current);
    setTimer(0);
  }

  // Live input level, so a silent or muted recording is caught before blaming the song.
  function startMeter(stream) {
    loudestRef.current = 0;
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      ctx.createMediaStreamSource(stream).connect(analyser);
      const buf = new Float32Array(analyser.fftSize);
      const tick = () => {
        analyser.getFloatTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
        const rms = Math.sqrt(sum / buf.length);
        loudestRef.current = Math.max(loudestRef.current, rms);
        setLevel(Math.min(1, rms * 8));
        meterRef.current.raf = requestAnimationFrame(tick);
      };
      meterRef.current = { ctx, raf: requestAnimationFrame(tick) };
    } catch {
      meterRef.current = null;
      loudestRef.current = 1; // no meter available: don't warn
    }
  }

  function stopMeter() {
    if (meterRef.current) {
      cancelAnimationFrame(meterRef.current.raf);
      meterRef.current.ctx.close().catch(() => {});
      meterRef.current = null;
    }
    setLevel(0);
  }

  async function getStream(kind) {
    if (kind === "tab") {
      // Chrome / Edge: pick the tab playing the song and tick "Share tab audio".
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: RAW_AUDIO });
      stream.getVideoTracks().forEach((t) => t.stop());
      if (!stream.getAudioTracks().length) {
        throw new Error("NO_TAB_AUDIO");
      }
      return new MediaStream(stream.getAudioTracks());
    }
    // Microphone: the browser's default processing, as the original page used. Its auto gain
    // lifts a quiet laptop mic to a level Shazam can match; for a song playing on this same
    // computer, the tab option above records it without the mic.
    return navigator.mediaDevices.getUserMedia({ audio: true });
  }

  async function startListening(kind = source) {
    setSource(kind);
    setResult(null);
    setError(null);
    chunksRef.current = [];

    const mime = pickMime();
    if (mime === null || !navigator.mediaDevices?.getUserMedia) {
      setError("This browser can't record audio. Try Chrome, Edge, Firefox or Safari.");
      return;
    }

    let stream;
    try {
      stream = await getStream(kind);
    } catch (e) {
      setError(e.message === "NO_TAB_AUDIO"
        ? "No sound was shared. Pick the tab playing the song and switch on \"Share tab audio\"."
        : kind === "tab"
          ? "Tab sharing was cancelled."
          : "Microphone access was blocked. Allow the microphone for this site in your browser settings.");
      return;
    }

    let recorder;
    try {
      recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    } catch {
      stream.getTracks().forEach((t) => t.stop());
      setError("This browser can't record audio here. Try Chrome or Edge.");
      return;
    }
    mediaRecorderRef.current = recorder;
    setListening(true);
    setStatus(kind === "tab" ? "🎧 Listening to the tab..." : "🎙 Listening...");
    startMeter(stream);

    recorder.ondataavailable = function(e) {
      if (e.data.size > 0) chunksRef.current.push(e.data);
    };

    recorder.onstop = async function() {
      stream.getTracks().forEach(function(t) { t.stop(); });
      stopTimer();
      stopMeter();
      setListening(false);
      const type = recorder.mimeType || mime || "audio/webm";
      const blob = new Blob(chunksRef.current, { type });
      if (loudestRef.current < QUIET_RMS) {
        setError(kind === "tab"
          ? "The shared tab was silent. Make sure the song is playing in that tab, then try again."
          : "The microphone barely heard anything. Turn the music up, bring the device closer, or use \"Listen to a browser tab\" if the song plays on this computer.");
        setStatus("");
        return;
      }
      setIdentifying(true);
      setStatus("🔍 Identifying song...");
      await identify(blob, type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm", kind);
      setIdentifying(false);
    };

    recorder.start(250);
    startTimer();

    setTimeout(function() {
      if (recorder.state === "recording") recorder.stop();
    }, RECORD_MS);
  }

  function stopEarly() {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === "recording") {
      mediaRecorderRef.current.stop();
    }
  }

  async function identify(blob, ext, kind) {
    try {
      const formData = new FormData();
      formData.append("file", blob, "audio." + ext);

      const res = await apiFetch("/recognize", { method: "POST", body: formData });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Couldn't reach the recognition service. The server may be waking up; try again in a moment.");
      }

      const data = await res.json();

      if (data.status === "found") {
        setResult({
          status: "found",
          title: data.title,
          artist: data.artist || "Unknown Artist",
          album: data.album || null,
          release_date: data.release_date || null,
          cover: data.cover || null,
          spotify: data.spotify || null,
          apple_music: data.apple_music || null,
          score: data.confidence,
          timecode: data.timecode || null,
        });
        setStatus("✅ Song identified!");
      } else if (data.status === "not_found") {
        setError("No match yet. Try again during the chorus, with the music a little louder"
          + (canCaptureTab && kind !== "tab" ? ", or use \"Listen to a browser tab\" if it's playing on this computer." : "."));
        setStatus("");
      } else {
        setError(data.message || "Recognition failed. Please try again.");
        setStatus("");
      }
    } catch (e) {
      setError(e.message);
      setStatus("");
    }
  }

  function reset() {
    setResult(null);
    setError(null);
    setStatus("");
  }

  var isActive  = listening || identifying;
  var btnBg     = listening
    ? "linear-gradient(135deg, var(--accent-secondary), var(--accent-primary))"
    : identifying
    ? "rgba(255, 0, 48, 0.08)"
    : "rgba(255, 0, 48, 0.12)";
  var btnBorder = isActive
    ? "2px solid var(--accent-primary)"
    : "2px solid rgba(255, 0, 48, 0.3)";
  var btnShadow = listening
    ? "0 0 60px var(--accent-glow-strong)"
    : "0 0 30px var(--accent-glow)";

  return (
    <div className="animate-in" style={{ maxWidth: 580, margin: "0 auto", textAlign: "center" }}>

      {/* Header */}
      <div className="page-header" style={{ marginBottom: 48 }}>
        <h2>
          <span className="gradient-text">Song</span> Recognition
        </h2>
        <p style={{ maxWidth: 420, margin: "0 auto" }}>
          Tap the mic, play music near your device, and we will identify the song in seconds.
        </p>
      </div>

      {/* Mic button area */}
      <div style={{ position: "relative", display: "inline-flex", alignItems: "center", justifyContent: "center", marginBottom: 36 }}>

        {/* Pulse ring 1 */}
        {listening
          ? <div style={{
              position: "absolute",
              width: 170, height: 170,
              borderRadius: "50%",
              border: "2px solid rgba(168,85,247,0.35)",
              top: -25, left: -25,
              animation: "ping 1.2s cubic-bezier(0,0,0.2,1) infinite",
            }} />
          : null
        }

        {/* Pulse ring 2 */}
        {listening
          ? <div style={{
              position: "absolute",
              width: 210, height: 210,
              borderRadius: "50%",
              border: "2px solid rgba(168,85,247,0.2)",
              top: -45, left: -45,
              animation: "ping 1.2s cubic-bezier(0,0,0.2,1) infinite",
              animationDelay: "0.4s",
            }} />
          : null
        }

        {/* Main button */}
        <button
          onClick={listening ? stopEarly : (identifying ? null : () => startListening("mic"))}
          disabled={identifying}
          style={{
            width: 120,
            height: 120,
            borderRadius: "50%",
            background: btnBg,
            border: btnBorder,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            cursor: identifying ? "not-allowed" : "pointer",
            transition: "all 0.3s ease",
            boxShadow: btnShadow,
            position: "relative",
            zIndex: 1,
          }}
        >
          {identifying
            ? <Loader size={38} color="var(--accent-primary)" style={{ animation: "spin 1s linear infinite" }} />
            : listening
            ? <MicOff size={38} color="#fff" />
            : <Mic size={38} color="var(--accent-primary)" />
          }
        </button>
      </div>

      {/* Timer bar when recording */}
      {listening
        ? <div style={{ marginBottom: 20 }}>
            <div style={{ width: 200, height: 4, borderRadius: 2, background: "rgba(255,255,255,0.06)", margin: "0 auto 10px", overflow: "hidden" }}>
              <div style={{
                height: "100%",
                width: ((timer / (RECORD_MS / 1000)) * 100) + "%",
                background: "var(--accent-gradient)",
                borderRadius: 2,
                transition: "width 1s linear",
              }} />
            </div>
            <div aria-label="Input level" style={{ width: 200, height: 6, borderRadius: 3, background: "rgba(255,255,255,0.06)", margin: "0 auto 10px", overflow: "hidden" }}>
              <div style={{ height: "100%", width: `${Math.round(level * 100)}%`, background: level > 0.05 ? "#22c55e" : "var(--text-dim)", transition: "width 0.08s linear" }} />
            </div>
            <p style={{ fontSize: "0.78rem", color: "var(--text-dim)", fontFamily: "var(--font-mono)" }}>
              {timer}s / {RECORD_MS / 1000}s · tap to stop early
            </p>
          </div>
        : null
      }

      {/* Status */}
      <div style={{ minHeight: 40, marginBottom: 28 }}>
        {status
          ? <p style={{ color: "var(--accent-secondary)", fontWeight: 600, fontSize: "0.95rem" }}>{status}</p>
          : null
        }
        {!isActive && !status && !result && !error
          ? <p style={{ color: "var(--text-muted)", fontSize: "0.88rem" }}>
              Tap the mic and hold your device near the speaker
            </p>
          : null
        }
        {!isActive && canCaptureTab
          ? <button className="btn btn-ghost btn-sm" onClick={() => startListening("tab")} style={{ marginTop: 10 }}>
              <MonitorSpeaker size={14} /> Song playing on this computer? Listen to a browser tab
            </button>
          : null
        }
      </div>

      {/* Error */}
      {error
        ? <div style={{ marginBottom: 24 }}>
            <div className="status status-error animate-in" style={{ textAlign: "left", marginBottom: 12 }}>
              {error}
            </div>
            <button
              onClick={() => startListening(source)}
              style={{ padding: "10px 24px", borderRadius: 10, background: "rgba(255, 0, 48, 0.08)", border: "1px solid rgba(255, 0, 48, 0.22)", color: "var(--accent-secondary)", fontSize: "0.84rem", fontWeight: 600, cursor: "pointer", display: "inline-flex", alignItems: "center", gap: 6 }}
            >
              <Search size={13} /> Try Again
            </button>
          </div>
        : null
      }

      {/* Result card */}
      {result
        ? <div className="card animate-in" style={{ padding: 28, textAlign: "left" }}>

            {/* Song info row */}
            <div style={{ display: "flex", gap: 20, alignItems: "center", marginBottom: 22 }}>

              {/* Cover art */}
              {result.cover
                ? <img
                    src={result.cover}
                    alt="album cover"
                    style={{ width: 88, height: 88, borderRadius: 12, objectFit: "cover", flexShrink: 0, border: "1px solid rgba(255,255,255,0.08)", boxShadow: "0 8px 24px rgba(0,0,0,0.4)" }}
                  />
                : <div style={{ width: 88, height: 88, borderRadius: 12, background: "rgba(255,0,48,0.08)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0, border: "1px solid rgba(255,0,48,0.2)" }}>
                    <Music size={32} color="var(--accent-primary)" />
                  </div>
              }

              {/* Text info */}
              <div style={{ flex: 1, minWidth: 0 }}>
                <p style={{ fontSize: "0.62rem", letterSpacing: "0.16em", textTransform: "uppercase", color: "rgba(255,0,48,0.7)", fontWeight: 700, marginBottom: 6, margin: "0 0 6px" }}>
                  Identified
                </p>
                <h3 style={{ fontSize: "1.15rem", fontWeight: 800, color: "var(--text-primary)", margin: "0 0 5px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {result.title}
                </h3>
                <p style={{ fontSize: "0.88rem", color: "var(--accent-secondary)", fontWeight: 600, margin: "0 0 4px" }}>
                  {result.artist}
                </p>
                {result.album
                  ? <p style={{ fontSize: "0.74rem", color: "var(--text-dim)", margin: 0 }}>
                      {result.album}
                      {result.release_date ? " · " + result.release_date.slice(0, 4) : ""}
                    </p>
                  : null
                }
                {result.timecode
                  ? <p style={{ fontSize: "0.7rem", color: "var(--text-dim)", margin: "4px 0 0", fontFamily: "var(--font-mono)" }}>
                      Matched at {result.timecode}
                    </p>
                  : null
                }
              </div>
            </div>

            {/* Divider */}
            <div style={{ height: 1, background: "rgba(255,255,255,0.06)", marginBottom: 18 }} />

            {/* Action buttons */}
            <div style={{ display: "flex", gap: 10 }}>
              {result.spotify
                ? <a
                    href={result.spotify}
                    target="_blank"
                    rel="noreferrer"
                    style={{ flex: 1, display: "flex", alignItems: "center", justifyContent: "center", gap: 6, padding: "11px 0", borderRadius: 10, background: "rgba(30,215,96,0.08)", border: "1px solid rgba(30,215,96,0.22)", color: "#1ed760", textDecoration: "none", fontSize: "0.82rem", fontWeight: 700 }}
                  >
                    <ExternalLink size={13} /> Spotify
                  </a>
                : null
              }
              {result.apple_music
                ? <a
                    href={result.apple_music}
                    target="_blank"
                    rel="noreferrer"
                    style={{ flex: 1, display: "flex", alignItems: "center", justifyContent: "center", gap: 6, padding: "11px 0", borderRadius: 10, background: "rgba(252,60,60,0.08)", border: "1px solid rgba(252,60,60,0.22)", color: "#fc3c3c", textDecoration: "none", fontSize: "0.82rem", fontWeight: 700 }}
                  >
                    <ExternalLink size={13} /> Apple Music
                  </a>
                : null
              }
              <button
                onClick={reset}
                style={{ flex: 1, display: "flex", alignItems: "center", justifyContent: "center", gap: 6, padding: "11px 0", borderRadius: 10, background: "rgba(255,0,48,0.08)", border: "1px solid rgba(255,0,48,0.22)", color: "var(--accent-secondary)", fontSize: "0.82rem", fontWeight: 700, cursor: "pointer" }}
              >
                <Search size={13} /> Identify Another
              </button>
            </div>
          </div>
        : null
      }

      {/* Empty state */}
      {!result && !error && !isActive
        ? <div style={{ marginTop: 40, display: "flex", gap: 8, justifyContent: "center", flexWrap: "wrap" }}>
            <span className="tag tag-sm">Shazam catalogue</span>
            <span className="tag tag-sm">Mic or browser tab</span>
            <span className="tag tag-sm">Results in ~15 s</span>
          </div>
        : null
      }

      {/* Animations */}
      <style>{`
        @keyframes ping {
          0%   { transform: scale(1);   opacity: 0.7; }
          100% { transform: scale(1.9); opacity: 0;   }
        }
        @keyframes spin {
          from { transform: rotate(0deg); }
          to   { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  );
}
