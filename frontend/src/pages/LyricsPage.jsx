import { useState } from "react";
import { Sparkles, MessageSquare, Copy, Download, RefreshCw, AlertCircle } from "lucide-react";

export default function LyricsPage({ tracks }) {
  const [selectedTrack, setSelectedTrack] = useState("");
  const [genre, setGenre] = useState("hiphop");
  const [mood, setMood] = useState("chill");
  const [subject, setSubject] = useState("");
  const [generating, setGenerating] = useState(false);
  const [lyrics, setLyrics] = useState("");

  const handleGenerate = () => {
    setGenerating(true);
    setLyrics("");
    setTimeout(() => {
      setGenerating(false);
      // Mock lyrics based on selected parameters
      if (genre === "hiphop" || genre === "trap") {
        setLyrics(
          `[Intro]\nYeah, uh-huh\nScanning through the grid, looking at the time\nAutoMix running, keeping up the rhyme...\n\n[Verse 1]\nDeep in the studio, bassline heavy\nKnocks in the background, fingers on the fader steady\nNeon red scanning lines mapping out the sound\nGot the system loaded up, bass shakes the ground\nStarted with a whisper, now we make it shout\nNeural network flow, that's what it's all about\nNo delay, no buffer, running at the peak\nEvery transient hitting, hear the monitors speak...\n\n[Chorus]\nBuild your dreams, write them on the wave\nEvery beat we generate, a record that we save\nAutoMix AI, flying through the sky\nKeep the tempo locked, never let the fire die...`
        );
      } else if (genre === "pop" || genre === "dance") {
        setLyrics(
          `[Verse 1]\nFlickering lights in the pitch black room\nWaiting for the kick drum, waiting for the boom\nHeartbeat pacing to the speed of the track\nWe go forward, never looking back...\n\n[Pre-Chorus]\nI feel the frequencies alignment\nBreaking out of the confinement\nLet the soundwaves take control\nDeep inside your soul...\n\n[Chorus]\nBuild your dreams, write them on the wave\nEvery beat we generate, a record that we save\nAutoMix AI, flying through the sky\nKeep the tempo locked, never let the fire die...`
        );
      } else {
        setLyrics(
          `[Intro]\n(Acoustic synth echoes)\n\n[Stanza 1]\nFloating in the cosmic dust, looking for a sign\nEvery single frequency slowly aligns\nSilent calculations in the background screen\nThe most beautiful melody that I've ever seen...\n\n[Chorus]\nBuild your dreams, write them on the wave\nEvery beat we generate, a record that we save\nAutoMix AI, flying through the sky\nKeep the tempo locked, never let the fire die...`
        );
      }
    }, 4000);
  };

  const handleCopy = () => {
    if (!lyrics) return;
    navigator.clipboard.writeText(lyrics);
    alert("Lyrics copied to clipboard!");
  };

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>
          AI <span className="gradient-text">Lyrics & Vocals</span>
        </h2>
        <p>
          Generate rhythm-aligned, thematic song lyrics that are automatically synced to the tempo (BPM) and emotional mood of your project.
        </p>
      </div>

      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        gap: 24,
      }}>
        {/* Left card: settings */}
        <div className="card" style={{ padding: 24 }}>
          <h3 style={{ fontSize: "1.05rem", fontWeight: 700, marginBottom: 20 }}>Lyrical Parameters</h3>

          {/* Sync with Track */}
          <div style={{ marginBottom: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase" }}>
                Sync with Track BPM & Key
              </label>
              <span style={{ fontSize: "0.65rem", fontWeight: 700, color: "var(--accent-secondary)", background: "rgba(255, 0, 48, 0.1)", padding: "2px 6px", borderRadius: 4 }}>Optional</span>
            </div>
            {tracks.length === 0 ? (
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", fontStyle: "italic" }}>
                No uploaded tracks found. The generator will use default tempo constraints.
              </p>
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
                <option value="">-- Let AI choose generic structure --</option>
                {tracks.map(t => (
                  <option key={t.file_id} value={t.file_id}>{t.filename} ({t.genre || "No Genre"} - {t.bpm || 120} BPM)</option>
                ))}
              </select>
            )}
          </div>

          {/* Genre */}
          <div style={{ marginBottom: 16 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Genre Style
            </label>
            <select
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
              <option value="hiphop">Hip Hop / Trap</option>
              <option value="pop">Modern Pop / R&B</option>
              <option value="dance">Dance / Electronic</option>
              <option value="ambient">Ambient / Indie</option>
            </select>
          </div>

          {/* Emotional Mood */}
          <div style={{ marginBottom: 16 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Emotional Mood
            </label>
            <select
              value={mood}
              onChange={(e) => setMood(e.target.value)}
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
              <option value="chill">Chill / Relatable</option>
              <option value="dark">Dark / Melancholic</option>
              <option value="hype">Hype / Energetic</option>
              <option value="reflective">Reflective / Storytelling</option>
            </select>
          </div>

          {/* Subject / Prompt */}
          <div style={{ marginBottom: 20 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Lyrical Topic / Theme
            </label>
            <input
              type="text"
              placeholder="e.g. late night driving, studio grind, artificial dreams..."
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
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
            />
          </div>

          <button
            className="btn btn-primary"
            disabled={generating}
            onClick={handleGenerate}
            style={{ width: "100%" }}
          >
            <Sparkles size={16} />
            {generating ? "Computing Verse Sequences..." : "Generate Lyrics"}
          </button>
        </div>

        {/* Right card: lyrics output */}
        <div className="card" style={{ padding: 24, minHeight: 400, display: "flex", flexDirection: "column" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
            <h3 style={{ fontSize: "1.05rem", fontWeight: 700 }}>Generated Song Script</h3>
            {lyrics && (
              <div style={{ display: "flex", gap: 8 }}>
                <button className="btn btn-secondary btn-sm" onClick={handleCopy} style={{ padding: "6px 10px" }}>
                  <Copy size={12} /> Copy
                </button>
              </div>
            )}
          </div>

          {generating ? (
            <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", padding: "40px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.88rem", fontWeight: 600 }}>Synthesizing Textures...</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Writing verses matching rhyming constraints and rhythmic subdivisions.</p>
            </div>
          ) : lyrics ? (
            <div
              className="animate-in"
              style={{
                flex: 1,
                background: "rgba(0,0,0,0.3)",
                border: "1px solid var(--border-color)",
                borderRadius: "var(--radius-md)",
                padding: 16,
                fontFamily: "var(--font-mono)",
                fontSize: "0.82rem",
                color: "var(--text-primary)",
                whiteSpace: "pre-line",
                overflowY: "auto",
                maxHeight: 350,
                lineHeight: 1.7,
              }}
            >
              {lyrics}
            </div>
          ) : (
            <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", color: "var(--text-muted)" }}>
              <MessageSquare size={32} color="var(--text-dim)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.88rem" }}>No Lyrics Generated</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4, textAlign: "center", maxWidth: 280 }}>
                Configure the topic, mood, and genre on the left, then click Generate to create lyrics.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
