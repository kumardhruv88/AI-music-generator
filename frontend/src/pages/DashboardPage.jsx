import { UploadCloud, BarChart2, Sliders, Wand2, Mic, Music, Flame, Sparkles, MessageSquare, RefreshCw } from "lucide-react";

export default function DashboardPage({ tracks, setPage }) {
  const stats = [
    { label: "Total Tracks", value: tracks.length, desc: "Uploaded files" },
    { label: "Analyzed", value: tracks.filter(t => t.analyzed).length, desc: "AI-processed tracks" },
    { label: "Mixes Created", value: 0, desc: "Continuous DJ sets" },
    { label: "AI Generations", value: 0, desc: "Created beats" },
  ];

  const coreFeatures = [
    { id: "upload", label: "Upload & Organize", Icon: UploadCloud, desc: "Import tracks, manage your audio library, view files.", color: "var(--accent-primary)" },
    { id: "analyze", label: "AI Analysis", Icon: BarChart2, desc: "Extract BPM, keys, genres, mood, vocal segments.", color: "var(--accent-primary)" },
    { id: "mix", label: "Smart Mix Engine", Icon: Sliders, desc: "Beatmatch tracks, mix transitions, adjust EQ.", color: "var(--accent-primary)" },
    { id: "generate", label: "Beat Generator", Icon: Wand2, desc: "AI prompt-to-beat synthesizer for custom backdrops.", color: "var(--accent-primary)" },
    { id: "shazam", label: "Song Identifier", Icon: Mic, desc: "Identify tunes in real-time using microphone recognition.", color: "var(--accent-primary)" },
  ];

  const tier4Features = [
    { id: "voice-to-beat", label: "Voice-To-Beat", Icon: Mic, desc: "Hum, whistle, or beatbox to generate a fully orchestrated instrumental track.", badge: "Beta" },
    { id: "style-transfer", label: "Style Transfer", Icon: Flame, desc: "Apply the stylistic aesthetics of iconic producers (Metro Boomin, Hans Zimmer, etc.) to your tracks.", badge: "New" },
    { id: "lyrics", label: "Lyrics Generator", Icon: MessageSquare, desc: "Generate neural vocals or rhythm-aligned text matching your beat's tempo, mood, and genre.", badge: "AI" },
    { id: "remix", label: "AI Remix Engine", Icon: RefreshCw, desc: "Deconstruct any song and instantly restructure it into a different style or genre dynamically.", badge: "Pro" },
  ];

  return (
    <div className="animate-in">
      {/* Header */}
      <div className="page-header">
        <h2>
          Studio <span className="gradient-text">Dashboard</span>
        </h2>
        <p>
          Welcome to the control center. Choose a core module or explore the advanced Tier 4 AI engines below to produce, analyze, and refine your audio.
        </p>
      </div>

      {/* Stats Row */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))",
        gap: 16,
        marginBottom: 32,
      }}>
        {stats.map((stat, i) => (
          <div key={i} className="card" style={{
            padding: "20px 24px",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between"
          }}>
            <p style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontWeight: 700, letterSpacing: "0.08em", textTransform: "uppercase" }}>
              {stat.label}
            </p>
            <h3 style={{ fontSize: "2rem", fontWeight: 800, margin: "8px 0 4px", color: "var(--text-primary)" }}>
              {stat.value}
            </h3>
            <p style={{ fontSize: "0.75rem", color: "var(--text-dim)" }}>
              {stat.desc}
            </p>
          </div>
        ))}
      </div>

      {/* Core Studio Modules */}
      <div style={{ marginBottom: 40 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 16 }}>
          <Sparkles size={16} color="var(--accent-primary)" />
          <h3 className="section-label" style={{ fontSize: "0.8rem", letterSpacing: "0.15em" }}>Core Studio Modules</h3>
        </div>
        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
          gap: 20
        }}>
          {coreFeatures.map((feat) => (
            <div
              key={feat.id}
              className="feature-card"
              onClick={() => setPage(feat.id)}
            >
              <div className="feature-card-icon" style={{ borderColor: "rgba(255, 0, 48, 0.15)" }}>
                <feat.Icon size={24} color="var(--accent-primary)" />
              </div>
              <h3>{feat.label}</h3>
              <p>{feat.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Tier 4 AI Features */}
      <div style={{ marginBottom: 40 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 16 }}>
          <Flame size={16} color="var(--accent-primary)" />
          <h3 className="section-label" style={{ fontSize: "0.8rem", letterSpacing: "0.15em" }}>Tier 4 AI Research (Experimental)</h3>
        </div>
        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
          gap: 20
        }}>
          {tier4Features.map((feat) => (
            <div
              key={feat.id}
              className="feature-card"
              onClick={() => setPage(feat.id)}
              style={{ position: "relative" }}
            >
              {/* Badge */}
              <span style={{
                position: "absolute",
                top: 12,
                right: 12,
                fontSize: "0.6rem",
                fontWeight: 800,
                color: "var(--accent-primary)",
                background: "rgba(255, 0, 48, 0.1)",
                border: "1px solid rgba(255, 0, 48, 0.3)",
                padding: "2px 8px",
                borderRadius: "var(--radius-full)",
                textTransform: "uppercase"
              }}>
                {feat.badge}
              </span>
              <div className="feature-card-icon" style={{
                background: "rgba(255, 0, 48, 0.05)",
                borderColor: "rgba(255, 0, 48, 0.2)"
              }}>
                <feat.Icon size={24} color="var(--accent-primary)" />
              </div>
              <h3>{feat.label}</h3>
              <p>{feat.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Recent Activity / Quick Tip */}
      <div className="card" style={{ padding: 24 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 12 }}>
          <div style={{
            width: 8,
            height: 8,
            borderRadius: "50%",
            backgroundColor: "var(--accent-primary)",
            boxShadow: "var(--shadow-glow)"
          }} />
          <h3 style={{ fontSize: "0.95rem", fontWeight: 700 }}>Pro Production Tip</h3>
        </div>
        <p style={{ fontSize: "0.88rem", color: "var(--text-secondary)", lineHeight: 1.6 }}>
          Start by uploading your raw audio tracks inside the <strong>Upload</strong> section. Once uploaded, navigate to <strong>AI Analysis</strong> to calculate precise BPM, keys, and vocals. The <strong>Smart Mix Engine</strong> can then leverage this data to blend your beats with matching keys and tempos seamlessly.
        </p>
      </div>
    </div>
  );
}
