import { useState } from "react";
import { Star, Check } from "lucide-react";
import { api } from "../../api";

const TAGS = [
  ["natural", "Natural"], ["great", "Sounds like me"], ["robotic", "Robotic"],
  ["muffled", "Muffled"], ["wrong-key", "Wrong key"], ["artifacts", "Glitches"],
  ["not-my-voice", "Not my voice"],
];

/** 1-5 stars + tags for a voice render. Each rating teaches the voice agent. */
export default function Rating({ renderId }) {
  const [stars, setStars] = useState(0);
  const [hover, setHover] = useState(0);
  const [tags, setTags] = useState([]);
  const [saved, setSaved] = useState(null);
  const [error, setError] = useState("");

  const send = async (rating, nextTags) => {
    setError("");
    try {
      setSaved(await api.rateRender(renderId, rating, nextTags));
    } catch (e) {
      setError(e.message);
    }
  };

  const pick = (n) => { setStars(n); send(n, tags); };
  const toggle = (t) => {
    const next = tags.includes(t) ? tags.filter((x) => x !== t) : [...tags, t];
    setTags(next);
    if (stars) send(stars, next);
  };

  return (
    <div style={{ padding: 14, borderRadius: "var(--radius-md)", background: "rgba(0,0,0,0.3)", border: "1px solid var(--border-color)" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
        <span style={{ fontSize: "0.82rem", fontWeight: 700 }}>How does it sound?</span>
        <div style={{ display: "flex", gap: 4 }} onMouseLeave={() => setHover(0)}>
          {[1, 2, 3, 4, 5].map((n) => (
            <button
              key={n}
              onClick={() => pick(n)}
              onMouseEnter={() => setHover(n)}
              aria-label={`${n} star${n > 1 ? "s" : ""}`}
              style={{ background: "none", border: "none", padding: 2, cursor: "pointer" }}
            >
              <Star size={20} color="var(--accent-primary)" fill={(hover || stars) >= n ? "var(--accent-primary)" : "none"} />
            </button>
          ))}
        </div>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
        {TAGS.map(([id, label]) => (
          <button
            key={id}
            onClick={() => toggle(id)}
            style={{
              fontSize: "0.72rem", padding: "4px 10px", borderRadius: 999, cursor: "pointer",
              border: `1px solid ${tags.includes(id) ? "rgba(229,57,53,0.5)" : "var(--border-color)"}`,
              background: tags.includes(id) ? "rgba(255,0,48,0.12)" : "transparent",
              color: tags.includes(id) ? "var(--accent-primary)" : "var(--text-secondary)",
            }}
          >
            {label}
          </button>
        ))}
      </div>
      {saved && (
        <p style={{ fontSize: "0.72rem", color: "var(--success)", marginTop: 10, display: "flex", gap: 6, alignItems: "center" }}>
          <Check size={13} /> Saved. The agent now favours "{saved.best_arm}" settings for your voice.
        </p>
      )}
      {error && <p style={{ fontSize: "0.72rem", color: "var(--warning)", marginTop: 10 }}>{error}</p>}
    </div>
  );
}
