/** Small form controls shared by the studio pages. */

export function Toggle({ options, value, onChange }) {
  return (
    <div style={{ display: "flex", gap: 6, background: "rgba(0,0,0,0.3)", padding: 4, borderRadius: "var(--radius-md)", border: "1px solid var(--border-color)" }}>
      {options.map((o) => (
        <button
          key={o.id}
          onClick={() => onChange(o.id)}
          style={{
            flex: 1, padding: "8px 10px", borderRadius: "var(--radius-sm, 6px)", border: "none", cursor: "pointer",
            fontSize: "0.8rem", fontWeight: 700, display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
            background: value === o.id ? "rgba(255, 0, 48, 0.15)" : "transparent",
            color: value === o.id ? "var(--accent-primary)" : "var(--text-secondary)",
          }}
        >
          {o.icon}{o.label}
        </button>
      ))}
    </div>
  );
}

export function Chip({ children }) {
  return (
    <span className="mono" style={{
      fontSize: "0.72rem", padding: "4px 10px", borderRadius: 999,
      background: "rgba(255,255,255,0.04)", border: "1px solid var(--border-color)", color: "var(--text-secondary)",
    }}>{children}</span>
  );
}
