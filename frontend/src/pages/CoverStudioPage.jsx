import { useEffect, useRef, useState } from "react";
import {
  Search, Disc3, Upload, Play, Pause, Check, Download, AlertTriangle, Mic2, Music, Layers, Wand2,
} from "lucide-react";
import { api } from "../api";
import WavePlayer from "./shared/WavePlayer";
import VoicePicker from "./shared/VoicePicker";
import Rating from "./shared/Rating";
import { Chip, Toggle } from "./shared/controls";
import { inputStyle, labelStyle } from "./shared/styles";

const MAX_SECTION = 60;
const KEYS = [
  { id: "auto", label: "Auto" },
  { id: "-12", label: "−1 oct" },
  { id: "0", label: "Original" },
  { id: "12", label: "+1 oct" },
];

const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function Slider({ label, value, min, max, step = 1, unit = "", onChange }) {
  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ ...labelStyle, marginBottom: 0 }}>{label}</span>
        <span className="mono" style={{ fontSize: "0.78rem", color: "var(--accent-primary)" }}>{value > 0 && unit === " dB" ? "+" : ""}{value}{unit}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))}
        style={{ width: "100%", accentColor: "var(--accent-primary)" }} />
    </div>
  );
}

function SongSearch({ picked, onPick }) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(null);
  const audioRef = useRef(null);

  useEffect(() => () => audioRef.current?.pause(), []);

  const search = async (e) => {
    e?.preventDefault();
    if (q.trim().length < 2) return;
    setBusy(true);
    setError("");
    try {
      setResults(await api.searchSongs(q.trim()));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const preview = (song) => {
    const audio = audioRef.current;
    if (!audio || !song.preview_url) return;
    if (playing === song.id) { audio.pause(); setPlaying(null); return; }
    audio.src = song.preview_url;
    audio.play().catch(() => {});
    setPlaying(song.id);
  };

  return (
    <div>
      <form onSubmit={search} style={{ display: "flex", gap: 8 }}>
        <div style={{ position: "relative", flex: 1 }}>
          <Search size={14} style={{ position: "absolute", left: 12, top: 12, color: "var(--text-dim)" }} />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search any song or artist"
            style={{ ...inputStyle, paddingLeft: 34 }} />
        </div>
        <button className="btn btn-secondary" type="submit" disabled={busy}>{busy ? "..." : "Search"}</button>
      </form>
      <audio ref={audioRef} onEnded={() => setPlaying(null)} hidden />
      {error && <p style={{ fontSize: "0.76rem", color: "var(--warning)", marginTop: 8 }}>{error}</p>}
      {results.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 10, maxHeight: 300, overflowY: "auto" }}>
          {results.map((s) => {
            const on = picked?.id === s.id;
            return (
              <div key={s.id} style={{
                display: "flex", alignItems: "center", gap: 10, padding: 8, borderRadius: "var(--radius-md)",
                background: on ? "rgba(255,0,48,0.08)" : "rgba(0,0,0,0.25)",
                border: `1px solid ${on ? "rgba(255,0,48,0.35)" : "var(--border-color)"}`,
              }}>
                {s.cover_url ? <img src={s.cover_url} alt="" width={40} height={40} style={{ borderRadius: 6, objectFit: "cover" }} />
                  : <Disc3 size={40} color="var(--text-dim)" />}
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontSize: "0.84rem", fontWeight: 700, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{s.title}</div>
                  <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                    {s.artist}{s.release_year ? ` · ${s.release_year}` : ""}{s.duration_s ? ` · ${fmt(s.duration_s)}` : ""}
                  </div>
                </div>
                {s.preview_url && (
                  <button className="btn btn-ghost btn-sm" onClick={() => preview(s)} aria-label="Preview">
                    {playing === s.id ? <Pause size={14} /> : <Play size={14} />}
                  </button>
                )}
                <button className={`btn btn-sm ${on ? "btn-primary" : "btn-secondary"}`} onClick={() => onPick(on ? null : s)}>
                  {on ? <Check size={14} /> : "Pick"}
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default function CoverStudioPage({ tracks, setTracks, setPage }) {
  const [song, setSong] = useState(null);
  const [fileId, setFileId] = useState("");
  const [uploading, setUploading] = useState(false);
  const [voiceId, setVoiceId] = useState("");
  const [start, setStart] = useState(0);
  const [length, setLength] = useState(30);
  const [key, setKey] = useState("auto");
  const [vocalGain, setVocalGain] = useState(0);
  const [musicGain, setMusicGain] = useState(0);
  const [fadeIn, setFadeIn] = useState(0.5);
  const [fadeOut, setFadeOut] = useState(2);
  const [running, setRunning] = useState(false);
  const [stage, setStage] = useState("");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [listen, setListen] = useState("cover");
  const fileRef = useRef(null);

  const track = tracks.find((t) => t.file_id === fileId);
  const duration = track?.duration || 0;
  const maxStart = Math.max(0, duration - 5);
  const end = duration ? Math.min(duration, start + length) : start + length;

  const upload = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      const res = await api.uploadFile(file);
      const files = await api.listFiles().catch(() => null);
      if (files && setTracks) {
        setTracks((prev) => {
          const known = new Set(prev.map((t) => t.file_id));
          const added = files.filter((f) => !known.has(f.file_id))
            .map((f) => ({ ...f, analyzed: false, uploadedAt: f.created_at }));
          return [...added, ...prev];
        });
      }
      setFileId(res.file_id);
      setStart(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const run = async () => {
    setRunning(true);
    setError("");
    setResult(null);
    setStage("queued");
    setProgress(0);
    try {
      const res = await api.cover({
        source_file_id: fileId, voice_id: voiceId, start_s: start, end_s: end,
        song: song ? { title: song.title, artist: song.artist, cover_url: song.cover_url } : null,
        pitch_shift: key === "auto" ? "auto" : Number(key),
        vocal_gain_db: vocalGain, music_gain_db: musicGain, fade_in_s: fadeIn, fade_out_s: fadeOut,
      }, (job) => {
        if (job.stage) setStage(job.stage);
        if (typeof job.progress === "number") setProgress(job.progress);
      });
      setResult(res);
      setListen("cover");
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const urls = result && {
    cover: result.output_url,
    original: api.fileUrl(result.stems.vocals_original),
    mine: api.fileUrl(result.stems.vocals_converted),
    music: api.fileUrl(result.stems.music),
  };

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>AI <span className="gradient-text">Cover Studio</span></h2>
        <p>
          Any song, sung in your voice. Find the song, add the audio file, pick a section, and the voice agent
          re-sings the vocal with your timbre, then mixes it back over the original music.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 24 }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div className="card" style={{ padding: 22 }}>
            <span style={labelStyle}>1 · Find the song</span>
            <SongSearch picked={song} onPick={setSong} />
            {song && (
              <p style={{ fontSize: "0.76rem", color: "var(--text-secondary)", marginTop: 10 }}>
                Covering <strong>{song.title}</strong> by {song.artist}. Now add the full song's audio below (the
                search preview is only 30 seconds).
              </p>
            )}
          </div>

          <div className="card" style={{ padding: 22 }}>
            <span style={labelStyle}>2 · Song audio</span>
            <div style={{ display: "flex", gap: 8 }}>
              <select value={fileId} onChange={(e) => { setFileId(e.target.value); setStart(0); }} style={{ ...inputStyle, flex: 1 }}>
                <option value="">-- From your library --</option>
                {tracks.map((t) => <option key={t.file_id} value={t.file_id}>{t.filename}{t.duration ? ` (${fmt(t.duration)})` : ""}</option>)}
              </select>
              <button className="btn btn-secondary" onClick={() => fileRef.current?.click()} disabled={uploading}>
                <Upload size={14} /> {uploading ? "..." : "Upload"}
              </button>
              <input ref={fileRef} type="file" accept="audio/*" onChange={upload} hidden />
            </div>

            {fileId && (
              <div style={{ marginTop: 16, display: "flex", flexDirection: "column", gap: 14 }}>
                <WavePlayer url={api.fileUrl(fileId)} height={56} />
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
                  <Slider label="Start" value={start} min={0} max={Math.round(maxStart) || 300} onChange={setStart} unit=" s" />
                  <Slider label="Length" value={length} min={10} max={MAX_SECTION} step={5} onChange={setLength} unit=" s" />
                </div>
                <p className="mono" style={{ fontSize: "0.74rem", color: "var(--text-dim)" }}>
                  Section {fmt(start)} → {fmt(end)} ({Math.round(end - start)} s). Free GPU covers are up to {MAX_SECTION} s.
                </p>
              </div>
            )}
          </div>

          <div className="card" style={{ padding: 22, display: "flex", flexDirection: "column", gap: 16 }}>
            <div>
              <span style={labelStyle}>3 · Your voice</span>
              <VoicePicker value={voiceId} onChange={setVoiceId} goToMyVoice={() => setPage?.("my-voice")} />
            </div>
            <div>
              <span style={labelStyle}>Key</span>
              <Toggle options={KEYS} value={key} onChange={setKey} />
              <p style={{ fontSize: "0.7rem", color: "var(--text-dim)", marginTop: 6 }}>
                Auto moves the melody by an octave when the singer's range is far from yours.
              </p>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
              <Slider label="Vocal" value={vocalGain} min={-12} max={12} onChange={setVocalGain} unit=" dB" />
              <Slider label="Music" value={musicGain} min={-12} max={12} onChange={setMusicGain} unit=" dB" />
              <Slider label="Fade in" value={fadeIn} min={0} max={5} step={0.5} onChange={setFadeIn} unit=" s" />
              <Slider label="Fade out" value={fadeOut} min={0} max={8} step={0.5} onChange={setFadeOut} unit=" s" />
            </div>
            <button className="btn btn-primary" onClick={run} disabled={!fileId || !voiceId || running}>
              <Wand2 size={16} /> {running ? "Singing it in your voice..." : "Create cover"}
            </button>
          </div>
        </div>

        <div className="card" style={{ padding: 24, display: "flex", flexDirection: "column", justifyContent: "center", minHeight: 320, alignSelf: "start", position: "sticky", top: 24 }}>
          {running ? (
            <div style={{ textAlign: "center", padding: "40px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700, textTransform: "capitalize" }}>{stage || "Working..."}</p>
              <div style={{ height: 4, background: "rgba(255,255,255,0.06)", borderRadius: 2, overflow: "hidden", margin: "14px auto 0", maxWidth: 280 }}>
                <div style={{ width: `${Math.round(progress * 100)}%`, height: "100%", background: "var(--accent-gradient)", transition: "width 0.4s ease" }} />
              </div>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 10 }}>
                Separating the vocal, converting it on a free GPU, then mixing. Usually 1–3 minutes.
              </p>
            </div>
          ) : error ? (
            <div style={{ textAlign: "center" }}>
              <AlertTriangle size={28} color="var(--accent-primary)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.9rem", fontWeight: 700 }}>Cover failed</p>
              <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 6 }}>{error}</p>
            </div>
          ) : result ? (
            <div className="animate-in" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
                {result.song?.cover_url && <img src={result.song.cover_url} alt="" width={56} height={56} style={{ borderRadius: 8 }} />}
                <div>
                  <h3 style={{ fontSize: "1.1rem", fontWeight: 800 }}>{result.song?.title || "Your cover"}</h3>
                  <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>{result.song?.artist ? `${result.song.artist} · ` : ""}in your voice</p>
                </div>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                <Chip>{Math.round(result.duration)} s</Chip>
                <Chip>{result.pitch_shift === 0 ? "Original key" : `${result.pitch_shift > 0 ? "+" : ""}${result.pitch_shift / 12} oct`}</Chip>
                <Chip>{result.arm} settings</Chip>
                {result.attempts > 1 && <Chip>{result.attempts} attempts</Chip>}
                {result.similarity != null && <Chip>similarity {Math.round(result.similarity * 100)}%</Chip>}
              </div>
              <Toggle value={listen} onChange={setListen} options={[
                { id: "cover", label: "Cover", icon: <Layers size={13} /> },
                { id: "original", label: "Original", icon: <Mic2 size={13} /> },
                { id: "mine", label: "My vocal", icon: <Mic2 size={13} /> },
                { id: "music", label: "Music", icon: <Music size={13} /> },
              ]} />
              <WavePlayer url={urls[listen]} />
              <Rating key={result.render_id} renderId={result.render_id} />
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                <a className="btn btn-primary btn-sm" href={result.output_url} download><Download size={14} /> Download cover</a>
                <a className="btn btn-secondary btn-sm" href={urls.mine} download><Download size={14} /> My vocal</a>
              </div>
            </div>
          ) : (
            <div style={{ textAlign: "center", color: "var(--text-muted)" }}>
              <Disc3 size={30} color="var(--text-dim)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.88rem" }}>Your cover appears here</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>
                You'll be able to A/B it against the original vocal and rate it, which tunes the agent to your voice.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
