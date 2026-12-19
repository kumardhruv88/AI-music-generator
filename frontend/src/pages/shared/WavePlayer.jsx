import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { Play, Pause } from "lucide-react";

/** Waveform player for a generated file. Pass `height` to make it smaller. */
export default function WavePlayer({ url, height = 80, color = "229, 57, 53" }) {
  const ref = useRef(null);
  const wsRef = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    if (!ref.current || !url) return undefined;
    const ws = WaveSurfer.create({
      container: ref.current,
      waveColor: `rgba(${color}, 0.35)`,
      progressColor: `rgba(${color}, 0.95)`,
      cursorColor: "rgba(255, 255, 255, 0.6)",
      barWidth: 3, barGap: 2, barRadius: 3, height, normalize: true,
    });
    ws.load(url).catch(() => {}); // aborted when the url changes or the player unmounts
    ws.on("ready", () => setReady(true));
    ws.on("play", () => setPlaying(true));
    ws.on("pause", () => setPlaying(false));
    ws.on("finish", () => setPlaying(false));
    wsRef.current = ws;
    return () => { ws.destroy(); wsRef.current = null; setReady(false); setPlaying(false); };
  }, [url, height, color]);

  const size = height >= 64 ? 52 : 40;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
      <button
        onClick={() => wsRef.current?.playPause()}
        disabled={!ready}
        aria-label={playing ? "Pause" : "Play"}
        style={{
          width: size, height: size, borderRadius: "50%", flexShrink: 0, cursor: ready ? "pointer" : "wait",
          backgroundColor: "rgba(255, 0, 48, 0.12)", border: "1px solid rgba(229,57,53,0.35)",
          display: "flex", alignItems: "center", justifyContent: "center",
        }}
      >
        {playing ? <Pause size={size / 2.6} color="var(--accent-primary)" />
          : <Play size={size / 2.6} color="var(--accent-primary)" style={{ marginLeft: 3 }} />}
      </button>
      <div ref={ref} style={{ flex: 1, minWidth: 0, borderRadius: "var(--radius-md)", overflow: "hidden" }} />
    </div>
  );
}
