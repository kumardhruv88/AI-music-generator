import { useState } from "react";
import { Feather, Download, AlertTriangle, Mic2, Bot, Music } from "lucide-react";
import { api } from "../api";
import WavePlayer from "./shared/WavePlayer";
import VoicePicker from "./shared/VoicePicker";
import Rating from "./shared/Rating";
import { Chip, Toggle } from "./shared/controls";
import { inputStyle, labelStyle } from "./shared/styles";

const GENRES = ["pop", "r&b", "hip hop", "rock", "lo-fi", "edm", "bollywood", "acoustic", "indie"];
const MOODS = ["uplifting", "romantic", "melancholic", "energetic", "chill", "dark", "nostalgic"];
const LANGUAGES = [
  { id: "English", code: "en" }, { id: "Hindi", code: "hi" }, { id: "Spanish", code: "es" },
  { id: "French", code: "fr" }, { id: "Japanese", code: "ja" }, { id: "Korean", code: "ko" },
];
const IDEAS = [
  "a late-night drive through the city after a breakup",
  "summer with my best friends, windows down",
  "missing home while chasing a dream",
];

export default function SingMySongPage({ setPage }) {
  const [prompt, setPrompt] = useState("");
  const [genre, setGenre] = useState("pop");
  const [mood, setMood] = useState("uplifting");
  const [language, setLanguage] = useState("English");
  const [duration, setDuration] = useState(30);
  const [voiceId, setVoiceId] = useState("");
  const [running, setRunning] = useState(false);
  const [stage, setStage] = useState("");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [listen, setListen] = useState("mine");

  const run = async () => {
    setRunning(true);
    setError("");
    setResult(null);
    setStage("writing lyrics");
    setProgress(0);
    try {
      const code = LANGUAGES.find((l) => l.id === language)?.code || "en";
      const res = await api.voiceSong({
        prompt: prompt.trim(), genre, mood, language, vocal_language: code, duration, voice_id: voiceId,
      }, (job) => {
        if (job.stage) setStage(job.stage);
        if (typeof job.progress === "number") setProgress(job.progress);
      });
      setResult(res);
      setListen("mine");
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const urls = result && {
    mine: result.output_url,
    ai: api.fileUrl(result.original_file_id),
    music: api.fileUrl(result.stems.music),
  };

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>Sing <span className="gradient-text">My Song</span></h2>
        <p>
          Describe a song. We write the lyrics, compose and produce it, then the voice agent sings it in your voice.
          Short by design: 15 to 60 seconds.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 24 }}>
        <div className="card" style={{ padding: 24, display: "flex", flexDirection: "column", gap: 16 }}>
          <div>
            <span style={labelStyle}>What's the song about?</span>
            <textarea
              value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={4} maxLength={500}
              placeholder="e.g. a late-night drive through the city after a breakup"
              style={{ ...inputStyle, resize: "vertical", lineHeight: 1.5 }}
            />
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 8 }}>
              {IDEAS.map((idea) => (
                <button key={idea} onClick={() => setPrompt(idea)} style={{
                  fontSize: "0.7rem", padding: "4px 10px", borderRadius: 999, cursor: "pointer",
                  border: "1px solid var(--border-color)", background: "transparent", color: "var(--text-secondary)",
                }}>{idea}</button>
              ))}
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
            <div>
              <span style={labelStyle}>Genre</span>
              <select value={genre} onChange={(e) => setGenre(e.target.value)} style={inputStyle}>
                {GENRES.map((g) => <option key={g} value={g}>{g}</option>)}
              </select>
            </div>
            <div>
              <span style={labelStyle}>Mood</span>
              <select value={mood} onChange={(e) => setMood(e.target.value)} style={inputStyle}>
                {MOODS.map((m) => <option key={m} value={m}>{m}</option>)}
              </select>
            </div>
            <div>
              <span style={labelStyle}>Language</span>
              <select value={language} onChange={(e) => setLanguage(e.target.value)} style={inputStyle}>
                {LANGUAGES.map((l) => <option key={l.id} value={l.id}>{l.id}</option>)}
              </select>
            </div>
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
              <span style={{ ...labelStyle, marginBottom: 0 }}>Length</span>
              <span className="mono" style={{ fontSize: "0.8rem", color: "var(--accent-primary)" }}>{duration} s</span>
            </div>
            <input type="range" min={15} max={60} step={5} value={duration} onChange={(e) => setDuration(Number(e.target.value))}
              style={{ width: "100%", accentColor: "var(--accent-primary)" }} />
          </div>

          <div>
            <span style={labelStyle}>Sung by</span>
            <VoicePicker value={voiceId} onChange={setVoiceId} goToMyVoice={() => setPage?.("my-voice")} />
          </div>

          <button className="btn btn-primary" onClick={run} disabled={prompt.trim().length < 3 || !voiceId || running}>
            <Feather size={16} /> {running ? "Making your song..." : "Write and sing it"}
          </button>
        </div>

        <div className="card" style={{ padding: 24, display: "flex", flexDirection: "column", justifyContent: "center", minHeight: 320, alignSelf: "start" }}>
          {running ? (
            <div style={{ textAlign: "center", padding: "40px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700, textTransform: "capitalize" }}>{stage || "Working..."}</p>
              <div style={{ height: 4, background: "rgba(255,255,255,0.06)", borderRadius: 2, overflow: "hidden", margin: "14px auto 0", maxWidth: 280 }}>
                <div style={{ width: `${Math.round(progress * 100)}%`, height: "100%", background: "var(--accent-gradient)", transition: "width 0.4s ease" }} />
              </div>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 10 }}>
                Lyrics, then the song, then your voice. Usually 2–4 minutes on free GPUs.
              </p>
            </div>
          ) : error ? (
            <div style={{ textAlign: "center" }}>
              <AlertTriangle size={28} color="var(--accent-primary)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700 }}>Couldn't make the song</p>
              <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 6 }}>{error}</p>
            </div>
          ) : result ? (
            <div className="animate-in" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div>
                <h3 style={{ fontSize: "1.2rem", fontWeight: 800, fontFamily: "'Instrument Serif', serif" }}>{result.title || "Your song"}</h3>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 8 }}>
                  <Chip>{genre}</Chip><Chip>{mood}</Chip><Chip>{Math.round(result.duration)} s</Chip>
                  <Chip>{result.arm} settings</Chip>
                </div>
              </div>
              <Toggle value={listen} onChange={setListen} options={[
                { id: "mine", label: "My voice", icon: <Mic2 size={13} /> },
                { id: "ai", label: "AI singer", icon: <Bot size={13} /> },
                { id: "music", label: "Music", icon: <Music size={13} /> },
              ]} />
              <WavePlayer url={urls[listen]} />
              <Rating key={result.render_id} renderId={result.render_id} />
              {result.lyrics && (
                <details>
                  <summary style={{ cursor: "pointer", fontSize: "0.8rem", fontWeight: 700 }}>Lyrics</summary>
                  <pre style={{
                    whiteSpace: "pre-wrap", fontFamily: "var(--font-sans)", fontSize: "0.8rem", lineHeight: 1.6,
                    color: "var(--text-secondary)", marginTop: 10, maxHeight: 260, overflowY: "auto",
                  }}>{result.lyrics}</pre>
                </details>
              )}
              <a className="btn btn-primary btn-sm" href={result.output_url} download style={{ alignSelf: "flex-start" }}>
                <Download size={14} /> Download song
              </a>
            </div>
          ) : (
            <div style={{ textAlign: "center", color: "var(--text-muted)" }}>
              <Feather size={30} color="var(--text-dim)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.88rem" }}>Your song appears here</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>
                Compare your voice with the AI singer, then rate it to tune the agent.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
