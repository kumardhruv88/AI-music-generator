import { useEffect, useRef, useState } from "react";
import {
  Search, Disc3, Upload, Play, Pause, Check, Download, AlertTriangle, Mic2, Music, Layers, Wand2, Zap,
  BookOpen, ChevronDown,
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

  const ctrlRef = useRef(null);
  const [searched, setSearched] = useState("");

  useEffect(() => () => { audioRef.current?.pause(); ctrlRef.current?.abort(); }, []);

  const runSearch = async (text) => {
    ctrlRef.current?.abort();
    const term = text.trim();
    if (term.length < 2) { setResults([]); setBusy(false); setError(""); return; }
    const ctrl = new AbortController();
    ctrlRef.current = ctrl;
    setBusy(true);
    setError("");
    try {
      const found = await api.searchSongs(term, 8, ctrl.signal);
      if (!ctrl.signal.aborted) { setResults(found); setSearched(term); }
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message);
    } finally {
      if (ctrlRef.current === ctrl) setBusy(false);
    }
  };

  // Search as you type: wait for a short pause so each keystroke isn't a request.
  useEffect(() => {
    const id = setTimeout(() => runSearch(q), 350);
    return () => clearTimeout(id);
  }, [q]);

  const search = (e) => { e?.preventDefault(); runSearch(q); };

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
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Start typing a song or artist..."
            aria-label="Search songs" style={{ ...inputStyle, paddingLeft: 34, paddingRight: 34 }} />
          {busy && <div className="spinner" style={{ position: "absolute", right: 12, top: 12, width: 14, height: 14 }} />}
        </div>
      </form>
      {!busy && !error && searched && searched === q.trim() && results.length === 0 && (
        <p style={{ fontSize: "0.76rem", color: "var(--text-dim)", marginTop: 8 }}>No songs found. Try the artist's name too.</p>
      )}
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

const GUIDE_KEY = "automix.coverGuide";

const STEPS = [
  { title: "Set up your voice", text: "In My Voice, read the consent phrase, then record a few takes of you singing. At least 8 seconds of clean singing is needed; 20–30 s gives the best likeness.", action: "my-voice" },
  { title: "Find the song", text: "Start typing a song or artist; results appear as you type. Press ▶ to check it's the right version, then Pick." },
  { title: "Choose the audio", text: "Full song · auto finds the complete original track for you, in high quality. Quick test · 30 s uses the search preview for a fast first try. Or upload your own file (MP3, WAV, M4A, up to 50 MB)." },
  { title: "Pick a section", text: "Set Start and Length (10–60 s). A chorus with one clear lead singer works best." },
  { title: "Tune the sound", text: "Choose your voice. Leave Key on Auto: it moves the melody an octave if the singer's range is far from yours. Adjust vocal / music levels and fades if you like." },
  { title: "Create and compare", text: "Create cover takes about 1–3 minutes. Then switch between Cover, Original, My vocal and Music to compare." },
  { title: "Rate it", text: "Your star rating teaches the voice agent which settings suit your voice, so each cover gets closer to you." },
];

const TIPS = [
  "Record your takes in a quiet room with no music playing behind you.",
  "Songs with a single lead vocal and little echo convert most cleanly.",
  "The free GPU has a daily limit. If a cover says the quota is used up, try again later.",
];

function AudioOption({ active, onClick, disabled, icon, title, text, badge }) {
  return (
    <button type="button" onClick={onClick} disabled={disabled}
      className={`btn ${active ? "btn-primary" : "btn-secondary"}`}
      style={{ flexDirection: "column", alignItems: "flex-start", gap: 2, padding: "12px 14px", height: "auto", textAlign: "left", position: "relative" }}>
      <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 700 }}>{icon} {title}</span>
      <span style={{ fontSize: "0.7rem", opacity: 0.8, fontWeight: 400, whiteSpace: "normal", lineHeight: 1.4 }}>{text}</span>
      {badge && !active && (
        <span style={{ position: "absolute", top: 6, right: 8, fontSize: "0.6rem", fontWeight: 700, letterSpacing: "0.05em", textTransform: "uppercase", color: "var(--accent-primary)" }}>{badge}</span>
      )}
    </button>
  );
}

function CoverGuide({ goToMyVoice }) {
  const [open, setOpen] = useState(() => {
    try { return localStorage.getItem(GUIDE_KEY) !== "closed"; } catch { return true; }
  });
  const toggle = () => {
    const next = !open;
    setOpen(next);
    try { localStorage.setItem(GUIDE_KEY, next ? "open" : "closed"); } catch { /* storage blocked */ }
  };

  return (
    <div className="card" style={{ padding: 0, marginBottom: 24, overflow: "hidden" }}>
      <button type="button" onClick={toggle} aria-expanded={open}
        style={{ width: "100%", display: "flex", alignItems: "center", gap: 10, padding: "16px 22px", background: "none", border: "none", color: "inherit", cursor: "pointer", textAlign: "left" }}>
        <BookOpen size={16} color="var(--accent-primary)" />
        <span style={{ fontWeight: 700, fontSize: "0.92rem", flex: 1 }}>How to make a cover</span>
        <span style={{ fontSize: "0.72rem", color: "var(--text-dim)" }}>{open ? "Hide" : "Show guide"}</span>
        <ChevronDown size={16} style={{ transform: open ? "rotate(180deg)" : "none", transition: "transform 0.2s ease", color: "var(--text-dim)" }} />
      </button>
      {open && (
        <div style={{ padding: "0 22px 20px" }}>
          <ol style={{ listStyle: "none", padding: 0, margin: 0, display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 12 }}>
            {STEPS.map((step, i) => (
              <li key={step.title} style={{ display: "flex", gap: 12, padding: 12, borderRadius: "var(--radius-md)", background: "rgba(0,0,0,0.25)", border: "1px solid var(--border-color)" }}>
                <span className="mono" style={{ flexShrink: 0, width: 24, height: 24, borderRadius: "50%", display: "grid", placeItems: "center", fontSize: "0.72rem", fontWeight: 700, background: "rgba(255,0,48,0.12)", color: "var(--accent-primary)" }}>{i + 1}</span>
                <div>
                  <div style={{ fontSize: "0.82rem", fontWeight: 700, marginBottom: 3 }}>{step.title}</div>
                  <div style={{ fontSize: "0.74rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>{step.text}</div>
                  {step.action && goToMyVoice && (
                    <button type="button" className="btn btn-ghost btn-sm" onClick={goToMyVoice} style={{ marginTop: 6, paddingLeft: 0 }}>
                      Open My Voice →
                    </button>
                  )}
                </div>
              </li>
            ))}
          </ol>
          <div style={{ marginTop: 14, fontSize: "0.74rem", color: "var(--text-dim)", lineHeight: 1.6 }}>
            <strong style={{ color: "var(--text-secondary)" }}>Tips · </strong>{TIPS.join(" ")}
          </div>
        </div>
      )}
    </div>
  );
}

export default function CoverStudioPage({ tracks, setTracks, setPage }) {
  const [song, setSong] = useState(null);
  const [fileId, setFileId] = useState("");
  const [uploading, setUploading] = useState(false);
  const [importing, setImporting] = useState(false);
  const [fetching, setFetching] = useState(false);
  const [matched, setMatched] = useState(null);
  const [audioError, setAudioError] = useState("");
  const [caps, setCaps] = useState({});
  const [source, setSource] = useState("");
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

  // Put a newly added file in the shared library and select it.
  const selectFile = async (res) => {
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
  };

  const upload = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setUploading(true);
    setAudioError("");
    try {
      await selectFile(await api.uploadFile(file));
      setSource("full");
    } catch (err) {
      setAudioError(err.message);
    } finally {
      setUploading(false);
    }
  };

  useEffect(() => { api.capabilities().then(setCaps); }, []);

  // A new pick invalidates the previous song's audio choice.
  useEffect(() => { setAudioError(""); setMatched(null); }, [song]);

  const takePreview = async () => {
    if (!song?.preview_url) return;
    setImporting(true);
    setAudioError("");
    try {
      await selectFile(await api.importPreview(song));
      setLength(30);
      setSource("preview");
    } catch (err) {
      setAudioError(err.message);
    } finally {
      setImporting(false);
    }
  };

  const takeFullSong = async () => {
    if (!song) return;
    setFetching(true);
    setAudioError("");
    try {
      const res = await api.fullSong(song);
      await selectFile(res);
      setMatched(res);
      setSource("auto");
    } catch (err) {
      setAudioError(err.message);
    } finally {
      setFetching(false);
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

      <CoverGuide goToMyVoice={setPage ? () => setPage("my-voice") : null} />

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 24 }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div className="card" style={{ padding: 22 }}>
            <span style={labelStyle}>1 · Find the song</span>
            <SongSearch picked={song} onPick={setSong} />
            {song && (
              <p style={{ fontSize: "0.76rem", color: "var(--text-secondary)", marginTop: 10 }}>
                Covering <strong>{song.title}</strong> by {song.artist}. Next, choose the audio to use below.
              </p>
            )}
          </div>

          <div className="card" style={{ padding: 22 }}>
            <span style={labelStyle}>2 · Song audio</span>
            {song && (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: 10, marginBottom: 14 }}>
                {caps.full_song && (
                  <AudioOption active={source === "auto"} onClick={takeFullSong} disabled={fetching}
                    icon={<Disc3 size={14} />} badge="Best"
                    title={fetching ? "Finding full song..." : "Full song · auto"}
                    text="We find and add the complete track for you. Pick any section." />
                )}
                {song.preview_url && (
                  <AudioOption active={source === "preview"} onClick={takePreview} disabled={importing}
                    icon={<Zap size={14} />} title={importing ? "Adding preview..." : "Quick test · 30 s"}
                    text="The 30 s search preview. Fastest first try." />
                )}
                <AudioOption active={source === "full"} onClick={() => fileRef.current?.click()} disabled={uploading}
                  icon={<Upload size={14} />} title={uploading ? "Uploading..." : "Upload a file"}
                  text={`Your own MP3 / WAV / M4A. Sections up to ${MAX_SECTION} s.`} />
              </div>
            )}
            {fetching && (
              <p style={{ fontSize: "0.74rem", color: "var(--text-secondary)", marginBottom: 12 }}>
                Finding the original recording and downloading it in high quality. This takes a few seconds.
              </p>
            )}
            {matched && source === "auto" && (
              <p style={{ fontSize: "0.74rem", color: "var(--text-secondary)", marginBottom: 12, display: "flex", alignItems: "center", gap: 6 }}>
                <Check size={13} color="var(--success, #22c55e)" />
                Full song: <strong>{matched.source.title}</strong> · {matched.source.artist}
                {matched.duration ? ` · ${fmt(matched.duration)}` : ""} · {matched.bitrate_kbps} kbps
              </p>
            )}
            {audioError && (
              <p style={{ fontSize: "0.76rem", color: "var(--warning)", marginBottom: 12 }}>{audioError}</p>
            )}
            {song && <span style={{ ...labelStyle, marginBottom: 6 }}>Or pick from your library</span>}
            <div style={{ display: "flex", gap: 8 }}>
              <select value={fileId} onChange={(e) => { setFileId(e.target.value); setStart(0); setSource(""); }} style={{ ...inputStyle, flex: 1 }}>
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
                {source === "preview" && (
                  <p style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
                    Quick test on the 30 s preview. Like it? Upload the full song above to cover any part of it.
                  </p>
                )}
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
