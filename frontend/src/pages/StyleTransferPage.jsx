import { useState } from "react";
import { Sparkles, Sliders, Download, Flame, AlertTriangle, Cpu, Zap } from "lucide-react";
import { api } from "../api";
import WavePlayer from "./shared/WavePlayer";
import { Chip, Toggle } from "./shared/controls";
import { inputStyle, labelStyle } from "./shared/styles";

const STYLES = [
  { id: "dark-trap", name: "Dark Trap", desc: "Heavy 808s, haunting bells, sparse rolling hi-hats.", tag: "Minor-key menace" },
  { id: "soul-hiphop", name: "Soul-Sample Hip-Hop", desc: "Chopped soul feel, boom-bap drums, warm vinyl and gospel chords.", tag: "Dusty and warm" },
  { id: "french-house", name: "French House", desc: "Filtered disco, pumping sidechain, four-on-the-floor and funky bass.", tag: "Filtered disco loops" },
  { id: "epic-cinematic", name: "Epic Cinematic", desc: "Huge drums, brass swells, string ostinatos and a cinematic build.", tag: "Trailer-scale" },
];

const LENGTHS = [15, 30, 60];

export default function StyleTransferPage({ tracks }) {
  const [selectedTrack, setSelectedTrack] = useState("");
  const [style, setStyle] = useState("dark-trap");
  const [intensity, setIntensity] = useState(60);
  const [start, setStart] = useState(0);
  const [length, setLength] = useState(30);
  const [mode, setMode] = useState("ai");
  const [processing, setProcessing] = useState(false);
  const [stage, setStage] = useState("");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [listen, setListen] = useState("styled");

  const handleApply = async () => {
    if (!selectedTrack) return;
    setProcessing(true);
    setResult(null);
    setError("");
    setStage("queued");
    setProgress(0);
    try {
      const res = await api.styleTransfer(
        { file_id: selectedTrack, style, intensity, start_s: Number(start) || 0, duration: length, mode },
        (job) => {
          if (job.stage) setStage(job.stage);
          if (typeof job.progress === "number") setProgress(job.progress);
        },
      );
      setResult(res);
      setListen("styled");
    } catch (e) {
      setError(e.message || "Style transfer failed");
    } finally {
      setProcessing(false);
    }
  };

  const source = tracks.find((t) => t.file_id === selectedTrack)?.filename;
  const styleName = STYLES.find((s) => s.id === result?.style)?.name;

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>
          AI <span className="gradient-text">Style Transfer</span>
        </h2>
        <p>
          Re-imagine any track in another genre. The AI keeps the song's structure, key and tempo while it
          rebuilds the sound around them. The intensity slider sets how far it moves from the original.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: 24 }}>
        {/* Left card: configuration */}
        <div className="card" style={{ padding: 24 }}>
          <h3 style={{ fontSize: "1.05rem", fontWeight: 700, marginBottom: 20 }}>Configure Transfer</h3>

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

          <div style={{ marginBottom: 16 }}>
            <label style={labelStyle}>Target Style</label>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {STYLES.map((p) => (
                <div
                  key={p.id}
                  onClick={() => setStyle(p.id)}
                  style={{
                    padding: 12,
                    background: style === p.id ? "rgba(255, 0, 48, 0.06)" : "rgba(0,0,0,0.3)",
                    border: style === p.id ? "1px solid rgba(255, 0, 48, 0.3)" : "1px solid var(--border-color)",
                    borderRadius: "var(--radius-md)", cursor: "pointer", transition: "all 0.2s ease",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                    <span style={{ fontSize: "0.88rem", fontWeight: 700, color: style === p.id ? "var(--accent-primary)" : "var(--text-primary)" }}>{p.name}</span>
                    {style === p.id ? <Sparkles size={12} color="var(--accent-primary)" />
                      : <span style={{ fontSize: "0.68rem", color: "var(--text-dim)" }}>{p.tag}</span>}
                  </div>
                  <p style={{ fontSize: "0.75rem", color: "var(--text-secondary)", lineHeight: 1.4 }}>{p.desc}</p>
                </div>
              ))}
            </div>
          </div>

          <div style={{ marginBottom: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <label style={{ ...labelStyle, marginBottom: 0 }}>Intensity</label>
              <span className="mono" style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--accent-primary)" }}>{intensity}%</span>
            </div>
            <input
              type="range" min={0} max={100} step={5} value={intensity}
              onChange={(e) => setIntensity(Number(e.target.value))}
              style={{ width: "100%", accentColor: "var(--accent-primary)", background: "var(--bg-secondary)", height: 4, borderRadius: 2 }}
            />
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.7rem", color: "var(--text-dim)", marginTop: 4 }}>
              <span>Close to original</span><span>Full restyle</span>
            </div>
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
                ? "ACE-Step Audio2Audio on a free GPU. If today's free quota is used up, the studio engine takes over."
                : "Builds the new drums, bass and chords on the server, locked to the song's beat grid and chords."}
            </p>
          </div>

          <button className="btn btn-primary" disabled={!selectedTrack || processing} onClick={handleApply} style={{ width: "100%" }}>
            <Flame size={16} />
            {processing ? "Restyling..." : "Apply Style Transfer"}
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
                Free GPU jobs can wait in a queue for a minute before they start.
              </p>
            </div>
          ) : error ? (
            <div style={{ textAlign: "center" }}>
              <AlertTriangle size={28} color="var(--accent-primary)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700 }}>Style transfer failed</p>
              <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 6 }}>{error}</p>
            </div>
          ) : result ? (
            <div className="animate-in" style={{ display: "flex", flexDirection: "column", gap: 18 }}>
              <div>
                <h3 style={{ fontSize: "1.1rem", fontWeight: 800, marginBottom: 4 }}>{result.title}</h3>
                <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                  <strong>{styleName}</strong>{source ? <> from <em>{source}</em></> : null}
                </p>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                <Chip>{Math.round(result.bpm)} BPM</Chip>
                <Chip>{result.key}</Chip>
                <Chip>{result.intensity}% intensity</Chip>
                <Chip>{result.mode === "ai" ? "AI engine" : "Studio engine"}</Chip>
              </div>

              <Toggle
                value={listen}
                onChange={setListen}
                options={[{ id: "original", label: "A · Original" }, { id: "styled", label: "B · Styled" }]}
              />
              <WavePlayer url={listen === "styled" ? result.output_url : result.original_url} />

              {result.warnings?.length > 0 && (
                <p style={{ fontSize: "0.78rem", color: "var(--warning)", display: "flex", gap: 8 }}>
                  <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 2 }} /> {result.warnings.join(" ")}
                </p>
              )}

              <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
                <a className="btn btn-primary btn-sm" href={result.output_url} download>
                  <Download size={14} /> Download Styled Track
                </a>
                <a className="btn btn-secondary btn-sm" href={result.original_url} download>
                  <Download size={14} /> Original Section
                </a>
              </div>
            </div>
          ) : (
            <div style={{ textAlign: "center", color: "var(--text-muted)" }}>
              <div style={{
                width: 56, height: 56, borderRadius: "50%", backgroundColor: "rgba(255,255,255,0.02)",
                display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 16px",
              }}>
                <Sliders size={24} color="var(--text-dim)" />
              </div>
              <p style={{ fontSize: "0.88rem" }}>Awaiting Configuration</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Pick a track, a style and an intensity, then apply.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
