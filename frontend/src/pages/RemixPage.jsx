import { useState } from "react";
import { Sparkles, Music, Download, Play, Pause, RefreshCw, Layers } from "lucide-react";

export default function RemixPage({ tracks }) {
  const [selectedTrack, setSelectedTrack] = useState("");
  const [remixGenre, setRemixGenre] = useState("synthwave");
  const [tempoMatch, setTempoMatch] = useState(true);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);

  const remixGenres = [
    { id: "synthwave", name: "80s Retro Synthwave", desc: "Heavy snare gates, pulsing synth basslines, and retro analog synthesizer pads." },
    { id: "lofi", name: "Chill Lo-Fi Hip Hop", desc: "Vinyl crackle filters, downsampled piano loops, and laidback swing drum beats." },
    { id: "edm", name: "Future Bass / EDM", desc: "Pumping sidechain gates, soaring lead synths, and epic festival riser transitions." },
    { id: "acoustic", name: "Acoustic / Orchestral", desc: "Intimate grand piano melodies, acoustic guitar strums, and warm cello overlays." },
  ];

  const handleRemix = () => {
    if (!selectedTrack) return;
    setProcessing(true);
    setResult(null);
    setTimeout(() => {
      setProcessing(false);
      const trackName = tracks.find(t => t.file_id === selectedTrack)?.filename || "track.wav";
      const formattedName = trackName.substring(0, trackName.lastIndexOf(".")) || trackName;
      setResult({
        filename: `${formattedName}_(${remixGenre}_remix).wav`,
        original: trackName,
        styleName: remixGenres.find(g => g.id === remixGenre)?.name || "AI Remix",
        bpm: remixGenre === "edm" ? 128 : remixGenre === "synthwave" ? 110 : remixGenre === "lofi" ? 85 : 75,
      });
    }, 5000);
  };

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>
          AI <span className="gradient-text">Remix Engine</span>
        </h2>
        <p>
          Deconstruct any audio file into isolated components (vocals, drums, synths) and re-synthesize them in an entirely different musical genre.
        </p>
      </div>

      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        gap: 24,
      }}>
        {/* Left card: configs */}
        <div className="card" style={{ padding: 24 }}>
          <h3 style={{ fontSize: "1.05rem", fontWeight: 700, marginBottom: 20 }}>Configure Remix Settings</h3>

          {/* Select source */}
          <div style={{ marginBottom: 16 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Select Source Track
            </label>
            {tracks.length === 0 ? (
              <div style={{
                padding: 12,
                background: "rgba(255, 0, 48, 0.05)",
                border: "1px solid rgba(255, 0, 48, 0.15)",
                borderRadius: "var(--radius-md)",
                fontSize: "0.85rem",
                color: "var(--text-secondary)",
                textAlign: "center"
              }}>
                No tracks in library. Please upload a track first.
              </div>
            ) : (
              <select
                value={selectedTrack}
                onChange={(e) => setSelectedTrack(e.target.value)}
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
                <option value="">-- Choose an uploaded track --</option>
                {tracks.map(t => (
                  <option key={t.file_id} value={t.file_id}>{t.filename}</option>
                ))}
              </select>
            )}
          </div>

          {/* Target Remix Style */}
          <div style={{ marginBottom: 20 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Target Remix Style
            </label>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {remixGenres.map(g => (
                <div
                  key={g.id}
                  onClick={() => setRemixGenre(g.id)}
                  style={{
                    padding: 12,
                    background: remixGenre === g.id ? "rgba(255, 0, 48, 0.06)" : "rgba(0,0,0,0.3)",
                    border: remixGenre === g.id ? "1px solid rgba(255, 0, 48, 0.3)" : "1px solid var(--border-color)",
                    borderRadius: "var(--radius-md)",
                    cursor: "pointer",
                    transition: "all 0.2s ease",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                    <span style={{ fontSize: "0.88rem", fontWeight: 700, color: remixGenre === g.id ? "var(--accent-primary)" : "var(--text-primary)" }}>{g.name}</span>
                    {remixGenre === g.id && <Sparkles size={12} color="var(--accent-primary)" />}
                  </div>
                  <p style={{ fontSize: "0.75rem", color: "var(--text-secondary)", lineHeight: 1.4 }}>{g.desc}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Stem Align Checkbox */}
          <div style={{ marginBottom: 20, display: "flex", alignItems: "center", gap: 10 }}>
            <input
              type="checkbox"
              id="tempoMatch"
              checked={tempoMatch}
              onChange={(e) => setTempoMatch(e.target.checked)}
              style={{ accentColor: "var(--accent-primary)", cursor: "pointer" }}
            />
            <label htmlFor="tempoMatch" style={{ fontSize: "0.82rem", color: "var(--text-secondary)", cursor: "pointer" }}>
              Enable Smart Key & Tempo Matching
            </label>
          </div>

          <button
            className="btn btn-primary"
            disabled={!selectedTrack || processing}
            onClick={handleRemix}
            style={{ width: "100%" }}
          >
            <RefreshCw size={16} />
            {processing ? "Deconstructing & Stemming Audio..." : "Generate AI Remix"}
          </button>
        </div>

        {/* Right card: status / result */}
        <div className="card" style={{ padding: 24, display: "flex", flexDirection: "column", justifyContent: "center", minHeight: 300 }}>
          {processing ? (
            <div style={{ textAlign: "center", padding: "40px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700 }}>Extracting Stems...</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Running demucs stem separation on backing arrangements and aligning vocal grids.</p>
            </div>
          ) : result ? (
            <div className="animate-in" style={{ textAlign: "center" }}>
              <div style={{
                width: 64, height: 64, borderRadius: "50%",
                backgroundColor: "rgba(255, 0, 48, 0.1)",
                display: "flex", alignItems: "center", justifyContent: "center",
                margin: "0 auto 16px",
                border: "1px solid rgba(255, 0, 48, 0.2)"
              }}>
                <Layers size={28} color="var(--accent-primary)" />
              </div>
              <h3 style={{ fontSize: "1.1rem", fontWeight: 800, marginBottom: 4 }}>Remix Successful</h3>
              <p style={{ fontSize: "0.85rem", color: "var(--text-secondary)", marginBottom: 20 }}>
                Successfully synthesized your track into the <strong>{result.styleName}</strong> aesthetic.
              </p>

              {/* Player mockup */}
              <div style={{
                background: "rgba(0,0,0,0.4)",
                padding: 16,
                borderRadius: "var(--radius-md)",
                border: "1px solid var(--border-color)",
                marginBottom: 20,
                display: "flex",
                alignItems: "center",
                gap: 16,
                textAlign: "left"
              }}>
                <button
                  onClick={() => setIsPlaying(!isPlaying)}
                  style={{
                    width: 36, height: 36, borderRadius: "50%",
                    backgroundColor: "var(--accent-primary)", border: "none",
                    display: "flex", alignItems: "center", justifyContent: "center",
                    cursor: "pointer"
                  }}
                >
                  {isPlaying ? <Pause size={16} color="white" /> : <Play size={16} color="white" style={{ marginLeft: 2 }} />}
                </button>
                <div style={{ flex: 1 }}>
                  <p style={{ fontSize: "0.8rem", fontWeight: 700, color: "white" }}>{result.filename}</p>
                  <div style={{
                    height: 3,
                    background: "rgba(255,255,255,0.1)",
                    borderRadius: 1.5,
                    marginTop: 8,
                    overflow: "hidden",
                    position: "relative"
                  }}>
                    <div style={{
                      width: isPlaying ? "100%" : "0%",
                      height: "100%",
                      background: "var(--accent-gradient)",
                      transition: isPlaying ? "width 10s linear" : "none"
                    }} />
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", gap: 12, justifyContent: "center" }}>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => alert("Mock download initiated.")}
                >
                  <Download size={14} /> Download Remix Stem Pack
                </button>
              </div>
            </div>
          ) : (
            <div style={{ textAlign: "center", color: "var(--text-muted)" }}>
              <div style={{
                width: 56, height: 56, borderRadius: "50%",
                backgroundColor: "rgba(255,255,255,0.02)",
                display: "flex", alignItems: "center", justifyContent: "center",
                margin: "0 auto 16px"
              }}>
                <RefreshCw size={24} color="var(--text-dim)" />
              </div>
              <p style={{ fontSize: "0.88rem" }}>Awaiting Configuration</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Select a source track and target remix style to initiate stem extraction and synthesis.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
