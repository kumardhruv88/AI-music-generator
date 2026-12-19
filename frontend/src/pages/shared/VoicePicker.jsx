import { useEffect, useState } from "react";
import { UserRound } from "lucide-react";
import { api } from "../../api";
import { inputStyle } from "./styles";

/** Dropdown of this browser's ready voices; links to My Voice when there are none. */
export default function VoicePicker({ value, onChange, goToMyVoice }) {
  const [voices, setVoices] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    api.listVoices()
      .then((all) => {
        if (!live) return;
        const ready = all.filter((v) => v.status === "ready");
        setVoices(ready);
        if (ready.length && !ready.some((v) => v.voice_id === value)) onChange(ready[0].voice_id);
      })
      .catch((e) => live && setError(e.message));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (error) return <p style={{ fontSize: "0.8rem", color: "var(--warning)" }}>{error}</p>;
  if (voices === null) return <div className="spinner" />;
  if (!voices.length) {
    return (
      <div style={{
        padding: 12, borderRadius: "var(--radius-md)", background: "rgba(255,0,48,0.05)",
        border: "1px solid rgba(255,0,48,0.15)", fontSize: "0.82rem", color: "var(--text-secondary)",
        display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10,
      }}>
        <span>No ready voice yet. Record about 10 seconds of singing first.</span>
        {goToMyVoice && (
          <button className="btn btn-secondary btn-sm" onClick={goToMyVoice}><UserRound size={13} /> My Voice</button>
        )}
      </div>
    );
  }
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)} style={inputStyle}>
      {voices.map((v) => (
        <option key={v.voice_id} value={v.voice_id}>
          {v.name} · {Math.round(v.reference_seconds)} s of reference
        </option>
      ))}
    </select>
  );
}
