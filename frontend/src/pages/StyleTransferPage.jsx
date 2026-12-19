import { useState } from "react";
import { Sparkles, Sliders, Music, Download, Play, Pause, Flame } from "lucide-react";

export default function StyleTransferPage({ tracks }) {
  const [selectedTrack, setSelectedTrack] = useState("");
  const [style, setStyle] = useState("dark-trap");
  const [intensity, setIntensity] = useState(70);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);

  const producerStyles = [
    { id: "dark-trap", name: "Dark Trap", desc: "Heavy 808s, haunting piano riffs, sparse rolling hi-hats.", tag: "Minor-key menace at 140 BPM" },
    { id: "soul-hiphop", name: "Soul-Sample Hip-Hop", desc: "Soul-sampled chops, punchy drums, grandiose orchestral chords.", tag: "Chopped soul loops, fresh synth pads" },
    { id: "french-house", name: "French House", desc: "Retro talkbox vocoders, pumping sidechain compression, 70s disco basslines.", tag: "Filtered disco loops, four on the floor" },
    { id: "epic-cinematic", name: "Epic Cinematic", desc: "Epic orchestration, soaring brass, pulsing sub bass hits.", tag: "Trailer-scale strings & brass" },
  ];

  const handleApply = () => {
    if (!selectedTrack) return;
    setProcessing(true);
    setResult(null);
    setTimeout(() => {
      setProcessing(false);
      const trackName = tracks.find(t => t.file_id === selectedTrack)?.filename || "track.wav";
      const formattedName = trackName.substring(0, trackName.lastIndexOf(".")) || trackName;
      setResult({
        filename: `${formattedName}_(${style}_style).wav`,
        original: trackName,
        styleName: producerStyles.find(p => p.id === style)?.name || "AI",
        duration: 120,
      });
    }, 5000);
  };

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>
          AI <span className="gradient-text">Style Transfer</span>
        </h2>
        <p>
          Apply the sonic fingerprints and arrangement aesthetics of legendary music producers onto your own stems or completed audio mixes.
        </p>
      </div>

      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        gap: 24,
      }}>
        {/* Left Card: Input selection & config */}
        <div className="card" style={{ padding: 24 }}>
          <h3 style={{ fontSize: "1.05rem", fontWeight: 700, marginBottom: 20 }}>Configure Transfer Parameters</h3>

          {/* Target Track */}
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

          {/* Producer Aesthetics */}
          <div style={{ marginBottom: 16 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Target Producer Aesthetic
            </label>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {producerStyles.map(p => (
                <div
                  key={p.id}
                  onClick={() => setStyle(p.id)}
                  style={{
                    padding: 12,
                    background: style === p.id ? "rgba(255, 0, 48, 0.06)" : "rgba(0,0,0,0.3)",
                    border: style === p.id ? "1px solid rgba(255, 0, 48, 0.3)" : "1px solid var(--border-color)",
                    borderRadius: "var(--radius-md)",
                    cursor: "pointer",
                    transition: "all 0.2s ease",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                    <span style={{ fontSize: "0.88rem", fontWeight: 700, color: style === p.id ? "var(--accent-primary)" : "var(--text-primary)" }}>{p.name}</span>
                    {style === p.id && <Sparkles size={12} color="var(--accent-primary)" />}
                  </div>
                  <p style={{ fontSize: "0.75rem", color: "var(--text-secondary)", lineHeight: 1.4 }}>{p.desc}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Intensity Slider */}
          <div style={{ marginBottom: 20 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase" }}>Aesthetic Blend Weight</label>
              <span className="mono" style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--accent-primary)" }}>{intensity}%</span>
            </div>
            <input
              type="range"
              min={10}
              max={100}
              value={intensity}
              onChange={(e) => setIntensity(Number(e.target.value))}
              style={{
                width: "100%",
                accentColor: "var(--accent-primary)",
                background: "var(--bg-secondary)",
                height: 4,
                borderRadius: 2,
              }}
            />
          </div>

          <button
            className="btn btn-primary"
            disabled={!selectedTrack || processing}
            onClick={handleApply}
            style={{ width: "100%" }}
          >
            <Flame size={16} />
            {processing ? "Re-synthesizing Sonic Elements..." : "Apply Style Transfer"}
          </button>
        </div>

        {/* Right Card: Status & Output */}
        <div className="card" style={{ padding: 24, display: "flex", flexDirection: "column", justifyContent: "center", minHeight: 300 }}>
          {processing ? (
            <div style={{ textAlign: "center", padding: "40px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700 }}>Extracting Transient Signals...</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Separating rhythmic stems and mapping spectral parameters of target model.</p>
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
                <Sparkles size={28} color="var(--accent-primary)" />
              </div>
              <h3 style={{ fontSize: "1.1rem", fontWeight: 800, marginBottom: 4 }}>Style Transfer Complete</h3>
              <p style={{ fontSize: "0.85rem", color: "var(--text-secondary)", marginBottom: 20 }}>
                Successfully injected <strong>{result.styleName}</strong> aesthetics onto <em>{result.original}</em>.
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
                      transition: isPlaying ? "width 8s linear" : "none"
                    }} />
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", gap: 12, justifyContent: "center" }}>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => alert("Mock download initiated.")}
                >
                  <Download size={14} /> Download Styled Track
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
                <Sliders size={24} color="var(--text-dim)" />
              </div>
              <p style={{ fontSize: "0.88rem" }}>Awaiting Configuration</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Select a source track and producer style to trigger the neural style transfer.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
