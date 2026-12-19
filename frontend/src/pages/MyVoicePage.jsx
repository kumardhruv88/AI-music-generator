import { useCallback, useEffect, useState } from "react";
import {
  UserRound, Plus, ShieldCheck, Mic2, Trash2, RefreshCw, CheckCircle2, AlertTriangle,
  XCircle, Lightbulb, TrendingUp, Sparkles,
} from "lucide-react";
import { api } from "../api";
import Recorder from "./shared/Recorder";
import { Chip } from "./shared/controls";
import { inputStyle, labelStyle } from "./shared/styles";

const READY_S = 8;
const GOOD_S = 20;
const STATUS = {
  pending_consent: { label: "Needs consent", color: "var(--warning)" },
  collecting: { label: "Collecting takes", color: "var(--accent-secondary)" },
  ready: { label: "Ready", color: "var(--success)" },
};
const ARM_NAMES = { balanced: "Balanced", detailed: "Detailed", "close-timbre": "Close timbre", natural: "Natural" };

function Section({ title, icon, children, step }) {
  return (
    <div className="card" style={{ padding: 22 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 16 }}>
        {step && (
          <span className="mono" style={{
            width: 24, height: 24, borderRadius: "50%", display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: "0.72rem", fontWeight: 800, background: "rgba(255,0,48,0.12)", color: "var(--accent-primary)",
          }}>{step}</span>
        )}
        {icon}
        <h3 style={{ fontSize: "1rem", fontWeight: 700 }}>{title}</h3>
      </div>
      {children}
    </div>
  );
}

function QualityReport({ quality, accepted }) {
  if (!quality) return null;
  const tone = quality.verdict === "fail" ? "var(--accent-primary)" : quality.verdict === "warn" ? "var(--warning)" : "var(--success)";
  const Icon = quality.verdict === "fail" ? XCircle : quality.verdict === "warn" ? AlertTriangle : CheckCircle2;
  return (
    <div style={{ padding: 12, borderRadius: "var(--radius-md)", border: `1px solid ${tone}`, background: "rgba(0,0,0,0.25)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        <Icon size={16} color={tone} />
        <span style={{ fontSize: "0.85rem", fontWeight: 700 }}>
          {accepted ? "Take added" : "Take not used"} · quality {quality.score}/100
        </span>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        <Chip>{quality.voiced_s?.toFixed(1)} s voiced</Chip>
        <Chip>SNR {Math.round(quality.snr_db)} dB</Chip>
        <Chip>{quality.clipping_pct?.toFixed(2)}% clipped</Chip>
        {quality.median_f0_hz && <Chip>{Math.round(quality.median_f0_hz)} Hz median pitch</Chip>}
      </div>
      {quality.issues?.length > 0 && (
        <ul style={{ margin: "8px 0 0 16px", fontSize: "0.76rem", color: "var(--text-secondary)" }}>
          {quality.issues.map((i) => <li key={i}>{i}</li>)}
        </ul>
      )}
    </div>
  );
}

function Consent({ voice, onUpdated }) {
  const [take, setTake] = useState(null);
  const [busy, setBusy] = useState(false);
  const [check, setCheck] = useState(null);
  const [error, setError] = useState("");

  const submit = async () => {
    setBusy(true);
    setError("");
    try {
      const res = await api.submitConsent(voice.voice_id, take.blob, take.name);
      setCheck(res.check);
      onUpdated(res.voice);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const renew = async () => {
    setError("");
    setCheck(null);
    try { onUpdated(await api.renewChallenge(voice.voice_id)); } catch (e) { setError(e.message); }
  };

  const expired = voice.challenge && new Date(voice.challenge.expires_at) < new Date();
  return (
    <Section step={1} title="Confirm it's your voice" icon={<ShieldCheck size={16} color="var(--accent-primary)" />}>
      <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginBottom: 12, lineHeight: 1.5 }}>
        Read this sentence aloud. It records your consent to clone your own voice, and the code words prove the
        recording is live. It also becomes your first voice sample.
      </p>
      {voice.challenge ? (
        <blockquote style={{
          margin: "0 0 14px", padding: "14px 16px", borderLeft: "3px solid var(--accent-primary)",
          background: "rgba(255,0,48,0.05)", borderRadius: "var(--radius-md)",
          fontFamily: "'Instrument Serif', serif", fontSize: "1.25rem", lineHeight: 1.4,
        }}>
          “{voice.challenge.phrase}”
        </blockquote>
      ) : null}
      {expired && <p style={{ fontSize: "0.78rem", color: "var(--warning)", marginBottom: 10 }}>This phrase expired. Get a new one.</p>}
      <Recorder maxSeconds={30} minSeconds={3} onTake={setTake} name="consent" disabled={busy || expired} />
      <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
        <button className="btn btn-primary" onClick={submit} disabled={!take || busy || expired} style={{ flex: 1 }}>
          {busy ? "Checking..." : "Verify consent"}
        </button>
        <button className="btn btn-secondary" onClick={renew} disabled={busy}><RefreshCw size={14} /> New phrase</button>
      </div>
      {check && !check.verified && (
        <div style={{ marginTop: 12, fontSize: "0.78rem", color: "var(--warning)" }}>
          <p>We heard: “{check.transcript || "nothing"}”. Match {Math.round(check.ratio * 100)}%.</p>
          {check.missing_codes?.length > 0 && <p>Missing code words: {check.missing_codes.join(", ")}.</p>}
          <p>Read the whole sentence clearly and try again ({voice.challenge?.attempts ?? 0} attempts used).</p>
        </div>
      )}
      {error && <p style={{ marginTop: 10, fontSize: "0.78rem", color: "var(--warning)" }}>{error}</p>}
    </Section>
  );
}

function Takes({ voice, onUpdated }) {
  const [take, setTake] = useState(null);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");
  const [recorderKey, setRecorderKey] = useState(0);

  const submit = async () => {
    setBusy(true);
    setError("");
    setReport(null);
    try {
      const res = await api.addVoiceSample(voice.voice_id, take.blob, take.name);
      setReport({ quality: res.quality, accepted: true });
      onUpdated(res.voice);
      setTake(null);
      setRecorderKey((k) => k + 1);
    } catch (e) {
      if (e.quality) setReport({ quality: e.quality, accepted: false });
      else setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const seconds = voice.reference_seconds || 0;
  return (
    <Section step={2} title="Sing a few takes" icon={<Mic2 size={16} color="var(--accent-primary)" />}>
      <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginBottom: 12, lineHeight: 1.5 }}>
        Sing 10–30 seconds of any song you know, in a quiet room, about a hand's width from the mic. Use your natural
        voice and range. The cleanest parts of all your takes become the reference clip the engine copies.
      </p>
      <div style={{ marginBottom: 14 }}>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.74rem", color: "var(--text-muted)", marginBottom: 6 }}>
          <span>Reference: {seconds.toFixed(1)} s</span>
          <span>{seconds >= GOOD_S ? "Great" : seconds >= READY_S ? `Ready · ${GOOD_S} s is best` : `${READY_S} s to unlock`}</span>
        </div>
        <div style={{ position: "relative", height: 6, background: "rgba(255,255,255,0.06)", borderRadius: 3, overflow: "hidden" }}>
          <div style={{ width: `${Math.min(100, (seconds / GOOD_S) * 100)}%`, height: "100%", background: "var(--accent-gradient)", transition: "width 0.4s ease" }} />
          <div style={{ position: "absolute", left: `${(READY_S / GOOD_S) * 100}%`, top: 0, bottom: 0, width: 2, background: "rgba(255,255,255,0.4)" }} />
        </div>
      </div>
      <Recorder key={recorderKey} maxSeconds={45} minSeconds={5} onTake={setTake} name="take" disabled={busy} />
      <button className="btn btn-primary" onClick={submit} disabled={!take || busy} style={{ width: "100%", marginTop: 12 }}>
        <Plus size={14} /> {busy ? "Checking quality..." : "Add take"}
      </button>
      {report && <div style={{ marginTop: 12 }}><QualityReport {...report} /></div>}
      {error && <p style={{ marginTop: 10, fontSize: "0.78rem", color: "var(--warning)" }}>{error}</p>}

      {voice.samples?.length > 0 && (
        <div style={{ marginTop: 16 }}>
          <span style={labelStyle}>Samples</span>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {voice.samples.map((s, i) => (
              <div key={s.sample_id} style={{
                display: "flex", alignItems: "center", gap: 10, fontSize: "0.78rem", padding: "8px 10px",
                borderRadius: "var(--radius-md)", background: "rgba(0,0,0,0.25)", border: "1px solid var(--border-color)",
              }}>
                <span className="mono" style={{ color: "var(--text-dim)" }}>#{i + 1}</span>
                <span style={{ flex: 1 }}>{s.kind === "consent" ? "Consent recording" : "Singing take"}</span>
                <span className="mono">{s.quality?.voiced_s?.toFixed(1)} s</span>
                <span className="mono" style={{ color: s.quality?.verdict === "pass" ? "var(--success)" : "var(--warning)" }}>
                  {s.quality?.score}/100
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </Section>
  );
}

function Reference({ voice }) {
  const [url, setUrl] = useState(null);
  useEffect(() => {
    let live = true;
    let made = null;
    if (voice.reference_url) {
      api.voiceReferenceUrl(voice.voice_id).then((u) => { made = u; if (live) setUrl(u); }).catch(() => {});
    }
    return () => { live = false; if (made) URL.revokeObjectURL(made); };
  }, [voice.voice_id, voice.reference_url, voice.reference_version]);

  if (!voice.reference_url) return null;
  return (
    <div>
      <span style={labelStyle}>Reference clip (what the engine copies)</span>
      {url ? <audio src={url} controls style={{ width: "100%", height: 36 }} /> : <div className="spinner" />}
    </div>
  );
}

function Insights({ voice }) {
  const [data, setData] = useState(null);
  useEffect(() => {
    let live = true;
    api.voiceInsights(voice.voice_id).then((d) => live && setData(d)).catch(() => {});
    return () => { live = false; };
  }, [voice.voice_id, voice.reference_version]);

  if (!data) return null;
  const top = Math.max(...data.arms.map((a) => a.score), 0.01);
  return (
    <Section title="What the agent has learnt" icon={<Sparkles size={16} color="var(--accent-primary)" />}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginBottom: 16 }}>
        {[
          ["Renders", data.renders],
          ["Avg rating", data.average_rating ? `${data.average_rating.toFixed(1)} / 5` : "—"],
          ["Trend", data.rating_trend == null ? "—" : `${data.rating_trend > 0 ? "+" : ""}${data.rating_trend}`],
        ].map(([k, v]) => (
          <div key={k} style={{ padding: 12, borderRadius: "var(--radius-md)", background: "rgba(0,0,0,0.3)", border: "1px solid var(--border-color)" }}>
            <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", textTransform: "uppercase", fontWeight: 700 }}>{k}</div>
            <div className="mono" style={{ fontSize: "1.1rem", fontWeight: 800, marginTop: 4 }}>{v}</div>
          </div>
        ))}
      </div>

      <span style={labelStyle}>Settings preference</span>
      <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: 16 }}>
        {data.arms.map((a) => (
          <div key={a.arm} style={{ display: "grid", gridTemplateColumns: "110px 1fr 44px", gap: 10, alignItems: "center", fontSize: "0.76rem" }}>
            <span style={{ fontWeight: a.arm === data.best_arm ? 800 : 500, color: a.arm === data.best_arm ? "var(--accent-primary)" : "var(--text-secondary)" }}>
              {ARM_NAMES[a.arm] || a.arm}
            </span>
            <div style={{ height: 6, background: "rgba(255,255,255,0.06)", borderRadius: 3, overflow: "hidden" }}>
              <div style={{ width: `${(a.score / top) * 100}%`, height: "100%", background: a.arm === data.best_arm ? "var(--accent-gradient)" : "rgba(255,255,255,0.25)" }} />
            </div>
            <span className="mono" style={{ textAlign: "right", color: "var(--text-dim)" }}>{Math.round(a.score * 100)}</span>
          </div>
        ))}
      </div>

      {data.suggestions.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {data.suggestions.map((s) => (
            <p key={s} style={{ fontSize: "0.78rem", color: "var(--text-secondary)", display: "flex", gap: 8 }}>
              <Lightbulb size={14} color="var(--warning)" style={{ flexShrink: 0, marginTop: 2 }} /> {s}
            </p>
          ))}
        </div>
      )}
      {data.rating_trend > 0 && (
        <p style={{ fontSize: "0.76rem", color: "var(--success)", display: "flex", gap: 8, marginTop: 10 }}>
          <TrendingUp size={14} /> Your ratings are improving as the agent learns.
        </p>
      )}
    </Section>
  );
}

export default function MyVoicePage() {
  const [voices, setVoices] = useState(null);
  const [selected, setSelected] = useState(null);
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [creating, setCreating] = useState(false);

  const load = useCallback(async () => {
    try {
      const list = await api.listVoices();
      setVoices(list);
      setSelected((cur) => cur && list.some((v) => v.voice_id === cur) ? cur : list[0]?.voice_id || null);
    } catch (e) {
      setError(e.message);
      setVoices([]);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const updated = (voice) => setVoices((list) => list.map((v) => (v.voice_id === voice.voice_id ? voice : v)));

  const create = async () => {
    setCreating(true);
    setError("");
    try {
      const voice = await api.createVoice(name.trim() || "My voice");
      setVoices((list) => [voice, ...(list || [])]);
      setSelected(voice.voice_id);
      setName("");
    } catch (e) {
      setError(e.message);
    } finally {
      setCreating(false);
    }
  };

  const remove = async (voice) => {
    if (!window.confirm(`Delete "${voice.name}" and all its recordings?`)) return;
    try {
      await api.deleteVoice(voice.voice_id);
      await load();
    } catch (e) {
      setError(e.message);
    }
  };

  const voice = voices?.find((v) => v.voice_id === selected);

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>My <span className="gradient-text">Voice</span></h2>
        <p>
          Clone your singing voice once and use it everywhere: covers of any song, or new songs written for you. Your
          voice stays private to this browser and is never used without your recorded consent.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "minmax(260px, 320px) minmax(0, 1fr)", gap: 24 }} className="voice-grid">
        {/* Voice list */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="card" style={{ padding: 18 }}>
            <label style={labelStyle}>New voice</label>
            <div style={{ display: "flex", gap: 8 }}>
              <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. My chest voice" maxLength={60} style={inputStyle}
                onKeyDown={(e) => e.key === "Enter" && create()} />
              <button className="btn btn-primary" onClick={create} disabled={creating} aria-label="Create voice"><Plus size={16} /></button>
            </div>
          </div>

          <div className="card" style={{ padding: 12 }}>
            {voices === null ? <div className="spinner" style={{ margin: 16 }} /> : voices.length === 0 ? (
              <p style={{ fontSize: "0.8rem", color: "var(--text-dim)", padding: 10 }}>No voices yet. Create one above to start.</p>
            ) : voices.map((v) => (
              <button
                key={v.voice_id}
                onClick={() => setSelected(v.voice_id)}
                style={{
                  width: "100%", textAlign: "left", display: "flex", alignItems: "center", gap: 10, padding: 12,
                  marginBottom: 4, borderRadius: "var(--radius-md)", cursor: "pointer",
                  background: v.voice_id === selected ? "rgba(255,0,48,0.08)" : "transparent",
                  border: `1px solid ${v.voice_id === selected ? "rgba(255,0,48,0.3)" : "transparent"}`, color: "inherit",
                }}
              >
                <UserRound size={18} color={STATUS[v.status]?.color} />
                <span style={{ flex: 1, minWidth: 0 }}>
                  <span style={{ display: "block", fontSize: "0.86rem", fontWeight: 700, overflow: "hidden", textOverflow: "ellipsis" }}>{v.name}</span>
                  <span style={{ fontSize: "0.7rem", color: STATUS[v.status]?.color }}>{STATUS[v.status]?.label || v.status}</span>
                </span>
                <span className="mono" style={{ fontSize: "0.7rem", color: "var(--text-dim)" }}>{Math.round(v.reference_seconds)} s</span>
              </button>
            ))}
          </div>
          {error && <p style={{ fontSize: "0.78rem", color: "var(--warning)" }}>{error}</p>}
        </div>

        {/* Selected voice */}
        <div style={{ display: "flex", flexDirection: "column", gap: 20, minWidth: 0 }}>
          {!voice ? (
            <div className="card" style={{ padding: 40, textAlign: "center", color: "var(--text-muted)" }}>
              <UserRound size={28} color="var(--text-dim)" style={{ marginBottom: 12 }} />
              <p style={{ fontSize: "0.88rem" }}>Create a voice to begin</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>
                It takes about a minute: read one sentence, then sing for 10–20 seconds.
              </p>
            </div>
          ) : (
            <>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
                <div>
                  <h3 style={{ fontSize: "1.2rem", fontWeight: 800 }}>{voice.name}</h3>
                  <span style={{ fontSize: "0.78rem", color: STATUS[voice.status]?.color }}>{STATUS[voice.status]?.label}</span>
                </div>
                <button className="btn btn-ghost btn-sm" onClick={() => remove(voice)}><Trash2 size={14} /> Delete</button>
              </div>

              {voice.status === "pending_consent" ? (
                <Consent voice={voice} onUpdated={updated} />
              ) : (
                <>
                  <Takes voice={voice} onUpdated={updated} />
                  <Reference voice={voice} />
                  <Insights voice={voice} />
                </>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
