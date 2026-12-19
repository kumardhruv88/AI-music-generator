import { useState } from "react";
import { Sparkles, Download, RefreshCw, Layers, AlertTriangle, Cpu, Zap, Mic2, Music } from "lucide-react";
import { api } from "../api";
import WavePlayer from "./shared/WavePlayer";
import { Chip, Toggle } from "./shared/controls";
import { inputStyle, labelStyle } from "./shared/styles";

const GENRES = [
  { id: "synthwave", name: "80s Retro Synthwave", bpm: 110, desc: "Gated snares, pulsing synth bass and retro analog pads." },
  { id: "lofi", name: "Chill Lo-Fi Hip Hop", bpm: 85, desc: "Vinyl crackle, dusty swung drums and warm keys." },
  { id: "edm", name: "Future Bass / EDM", bpm: 128, desc: "Four-on-the-floor, sidechained bass and big festival chords." },
  { id: "acoustic", name: "Acoustic", bpm: 75, desc: "Soft drums, warm piano, guitar and upright bass." },
];

const LENGTHS = [15, 30, 60];

export default function RemixPage({ tracks }) {
  const [selectedTrack, setSelectedTrack] = useState("");
  const [genre, setGenre] = useState("synthwave");
  const [tempoMatch, setTempoMatch] = useState(true);
  const [start, setStart] = useState(0);
  const [length, setLength] = useState(30);
  const [mode, setMode] = useState("ai");
  const [processing, setProcessing] = useState(false);
  const [stage, setStage] = useState("");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [listen, setListen] = useState("mix");

  const handleRemix = async () => {
    if (!selectedTrack) return;
    setProcessing(true);
    setResult(null);
    setError("");
    setStage("queued");
    setProgress(0);
    try {
      const res = await api.remix(
        { file_id: selectedTrack, genre, tempo_match: tempoMatch, start_s: Number(start) || 0, duration: length, mode },
        (job) => {
          if (job.stage) setStage(job.stage);
          if (typeof job.progress === "number") setProgress(job.progress);
        },
      );
      setResult(res);
      setListen("mix");
    } catch (e) {
      setError(e.message || "Remix failed");
    } finally {
      setProcessing(false);
    }
  };

  const source = tracks.find((t) => t.file_id === selectedTrack)?.filename;
  const urls = result && { mix: result.output_url, vocals: result.vocals_url, instrumental: result.instrumental_url };

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>
          AI <span className="gradient-text">Remix Engine</span>
        </h2>
        <p>
          Keep the vocal and rebuild everything under it in a new genre. The song's key and chords carry over, and the
          vocal is tempo-matched to the new groove.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: 24 }}>
        {/* Left card: configuration */}
        <div className="card" style={{ padding: 24 }}>
          <h3 style={{ fontSize: "1.05rem", fontWeight: 700, marginBottom: 20 }}>Configure Remix</h3>

          <div style={{ marginBottom: 16 }}>
            <label style={labelStyle}>Source Track</label>
            {tracks.length === 0 ? (
              <div style={{
                padding: 12, background: "rgba(255, 0, 48, 0.05)", border: "1px solid rgba(255, 0, 48, 0.15)",
                borderRadius: "var(--radius-md)", fontSize: "0.85rem", color: "var(--text-secondary)", textAlign: "center",
              }}>
                No tracks in library. Please upload a track first.
              </div>
            ) : (
              <select value={selectedTrack} onChange={(e) => setSelectedTrack(e.target.value)} style={inputStyle}>
                <option value="">-- Choose an uploaded track --</option>
                {tracks.map((t) => (
                  <option key={t.file_id} value={t.file_id}>{t.filename}</option>
                ))}
              </select>
            )}
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 16 }}>
            <div>
              <label style={labelStyle}>Start (seconds)</label>
              <input type="number" min={0} step={1} value={start} onChange={(e) => setStart(e.target.value)} style={inputStyle} />
            </div>
            <div>
              <label style={labelStyle}>Length</label>
              <select value={length} onChange={(e) => setLength(Number(e.target.value))} style={inputStyle}>
                {LENGTHS.map((l) => <option key={l} value={l}>{l} seconds</option>)}
              </select>
            </div>
          </div>

          <div style={{ marginBottom: 20 }}>
            <label style={labelStyle}>Target Remix Style</label>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {GENRES.map((g) => (
                <div
                  key={g.id}
                  onClick={() => setGenre(g.id)}
                  style={{
                    padding: 12,
                    background: genre === g.id ? "rgba(255, 0, 48, 0.06)" : "rgba(0,0,0,0.3)",
                    border: genre === g.id ? "1px solid rgba(255, 0, 48, 0.3)" : "1px solid var(--border-color)",
                    borderRadius: "var(--radius-md)", cursor: "pointer", transition: "all 0.2s ease",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                    <span style={{ fontSize: "0.88rem", fontWeight: 700, color: genre === g.id ? "var(--accent-primary)" : "var(--text-primary)" }}>{g.name}</span>
                    {genre === g.id ? <Sparkles size={12} color="var(--accent-primary)" />
                      : <span className="mono" style={{ fontSize: "0.68rem", color: "var(--text-dim)" }}>{g.bpm} BPM</span>}
                  </div>
                  <p style={{ fontSize: "0.75rem", color: "var(--text-secondary)", lineHeight: 1.4 }}>{g.desc}</p>
                </div>
              ))}
            </div>
          </div>

          <div style={{ marginBottom: 16, display: "flex", alignItems: "center", gap: 10 }}>
            <input
              type="checkbox" id="tempoMatch" checked={tempoMatch}
              onChange={(e) => setTempoMatch(e.target.checked)}
              style={{ accentColor: "var(--accent-primary)", cursor: "pointer" }}
            />
            <label htmlFor="tempoMatch" style={{ fontSize: "0.82rem", color: "var(--text-secondary)", cursor: "pointer" }}>
              Match the vocal to the genre's tempo (within 15%)
            </label>
          </div>

          <div style={{ marginBottom: 20 }}>
            <label style={labelStyle}>Engine</label>
            <Toggle
              value={mode}
              onChange={setMode}
              options={[
                { id: "ai", label: "AI (free GPU)", icon: <Zap size={13} /> },
                { id: "studio", label: "Studio (instant)", icon: <Cpu size={13} /> },
              ]}
            />
            <p style={{ fontSize: "0.72rem", color: "var(--text-dim)", marginTop: 6, lineHeight: 1.4 }}>
              {mode === "ai"
                ? "Vocals separated and a new instrumental produced on free GPUs. The studio engine takes over if today's quota is used up."
                : "The new instrumental is arranged on the server from the song's own chords. Instant and always available."}
            </p>
          </div>

          <button className="btn btn-primary" disabled={!selectedTrack || processing} onClick={handleRemix} style={{ width: "100%" }}>
            <RefreshCw size={16} />
            {processing ? "Remixing..." : "Generate AI Remix"}
          </button>
        </div>

        {/* Right card: status and output */}
        <div className="card" style={{ padding: 24, display: "flex", flexDirection: "column", justifyContent: "center", minHeight: 300 }}>
          {processing ? (
            <div style={{ textAlign: "center", padding: "40px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700, textTransform: "capitalize" }}>{stage || "Working..."}</p>
              <div style={{ height: 4, background: "rgba(255,255,255,0.06)", borderRadius: 2, overflow: "hidden", margin: "14px auto 0", maxWidth: 280 }}>
                <div style={{ width: `${Math.round(progress * 100)}%`, height: "100%", background: "var(--accent-gradient)", transition: "width 0.4s ease" }} />
              </div>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 10 }}>
                Separation, a new instrumental, then tempo-matching and mixing.
              </p>
            </div>
          ) : error ? (
            <div style={{ textAlign: "center" }}>
              <AlertTriangle size={28} color="var(--accent-primary)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700 }}>Remix failed</p>
              <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 6 }}>{error}</p>
            </div>
          ) : result ? (
            <div className="animate-in" style={{ display: "flex", flexDirection: "column", gap: 18 }}>
              <div>
                <h3 style={{ fontSize: "1.1rem", fontWeight: 800, marginBottom: 4 }}>{result.title}</h3>
                {source && <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>from <em>{source}</em></p>}
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                <Chip>{Math.round(result.original_bpm)} → {Math.round(result.bpm)} BPM</Chip>
                <Chip>{result.key}</Chip>
                <Chip>{result.mode === "ai" ? "AI instrumental" : "Studio instrumental"}</Chip>
                <Chip>{result.separation === "lite" ? "Lite separation" : "GPU separation"}</Chip>
              </div>

              <Toggle
                value={listen}
                onChange={setListen}
                options={[
                  { id: "mix", label: "Remix", icon: <Layers size={13} /> },
                  { id: "vocals", label: "Vocals", icon: <Mic2 size={13} /> },
                  { id: "instrumental", label: "Music", icon: <Music size={13} /> },
                ]}
              />
              <WavePlayer url={urls[listen]} />

              {result.warnings?.length > 0 && (
                <p style={{ fontSize: "0.78rem", color: "var(--warning)", display: "flex", gap: 8 }}>
                  <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 2 }} /> {result.warnings.join(" ")}
                </p>
              )}

              <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
                <a className="btn btn-primary btn-sm" href={result.output_url} download>
                  <Download size={14} /> Download Remix
                </a>
                <a className="btn btn-secondary btn-sm" href={result.vocals_url} download>
                  <Download size={14} /> Vocals
                </a>
                <a className="btn btn-secondary btn-sm" href={result.instrumental_url} download>
                  <Download size={14} /> Instrumental
                </a>
              </div>
            </div>
          ) : (
            <div style={{ textAlign: "center", color: "var(--text-muted)" }}>
              <div style={{
                width: 56, height: 56, borderRadius: "50%", backgroundColor: "rgba(255,255,255,0.02)",
                display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 16px",
              }}>
                <Layers size={24} color="var(--text-dim)" />
              </div>
              <p style={{ fontSize: "0.88rem" }}>Awaiting Configuration</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Pick a track and a genre to build the remix.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
