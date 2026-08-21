import { useState, useRef, useEffect } from "react";
import { Mic, Square, Sparkles, Play, Pause, Download, Volume2, Trash2 } from "lucide-react";

export default function VoiceToBeatPage() {
  const [recording, setRecording] = useState(false);
  const [audioUrl, setAudioUrl] = useState(null);
  const [generating, setGenerating] = useState(false);
  const [generatedBeat, setGeneratedBeat] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [instrument, setInstrument] = useState("synth");
  const [genre, setGenre] = useState("trap");
  const [bpm, setBpm] = useState(120);

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const canvasRef = useRef(null);
  const animationRef = useRef(null);
  const audioContextRef = useRef(null);
  const synthIntervalRef = useRef(null);

  // Visualize recording
  useEffect(() => {
    if (!recording) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    
    // Waveform visualization mockup
    let phase = 0;
    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "var(--accent-primary)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      
      for (let x = 0; x < canvas.width; x++) {
        const amplitude = 15 + Math.sin(phase + x * 0.05) * 10 * (Math.random() * 0.5 + 0.5);
        const y = canvas.height / 2 + Math.sin(x * 0.03 + phase) * amplitude;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      phase += 0.15;
      animationRef.current = requestAnimationFrame(draw);
    };
    
    draw();
    return () => cancelAnimationFrame(animationRef.current);
  }, [recording]);

  // Start Mic Recording
  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorderRef.current = new MediaRecorder(stream);
      audioChunksRef.current = [];

      mediaRecorderRef.current.ondataavailable = (event) => {
        audioChunksRef.current.push(event.data);
      };

      mediaRecorderRef.current.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: "audio/wav" });
        const url = URL.createObjectURL(audioBlob);
        setAudioUrl(url);
        stream.getTracks().forEach(t => t.stop());
      };

      mediaRecorderRef.current.start();
      setRecording(true);
      setAudioUrl(null);
      setGeneratedBeat(null);
    } catch (err) {
      console.warn("Microphone access denied, using simulated recorder:", err);
      // Fallback: simulated recording
      setRecording(true);
      setAudioUrl(null);
      setGeneratedBeat(null);
      setTimeout(() => {
        setRecording(false);
        setAudioUrl("simulated-mic-url");
      }, 4000);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && recording) {
      mediaRecorderRef.current.stop();
    }
    setRecording(false);
  };

  // Web Audio Beat Synthesis
  const playSynthesizedBeat = () => {
    if (isPlaying) {
      stopSynthesizedBeat();
      return;
    }

    if (!audioContextRef.current) {
      audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)();
    }
    const ctx = audioContextRef.current;
    if (ctx.state === "suspended") ctx.resume();

    setIsPlaying(true);
    const stepDuration = 60 / bpm / 2; // 8th notes
    let step = 0;

    const playStep = () => {
      const time = ctx.currentTime;

      // Simple Kick (step 0, 4, 8, 12)
      if (step % 4 === 0) {
        const kick = ctx.createOscillator();
        const kickGain = ctx.createGain();
        kick.connect(kickGain);
        kickGain.connect(ctx.destination);

        kick.frequency.setValueAtTime(150, time);
        kick.frequency.exponentialRampToValueAtTime(0.01, time + 0.3);
        
        kickGain.gain.setValueAtTime(1.0, time);
        kickGain.gain.exponentialRampToValueAtTime(0.01, time + 0.3);

        kick.start(time);
        kick.stop(time + 0.3);
      }

      // Simple Snare (step 4, 12)
      if (step % 8 === 4) {
        const snare = ctx.createOscillator();
        const snareGain = ctx.createGain();
        snare.type = "triangle";
        snare.connect(snareGain);
        snareGain.connect(ctx.destination);

        snare.frequency.setValueAtTime(300, time);
        snareGain.gain.setValueAtTime(0.6, time);
        snareGain.gain.exponentialRampToValueAtTime(0.01, time + 0.15);

        snare.start(time);
        snare.stop(time + 0.15);
      }

      // Melody / Synth bassline
      if (instrument === "synth" || instrument === "piano") {
        const synth = ctx.createOscillator();
        const synthGain = ctx.createGain();
        synth.type = instrument === "synth" ? "sawtooth" : "sine";
        synth.connect(synthGain);
        synthGain.connect(ctx.destination);

        // Simple bass pattern
        const notes = genre === "trap" ? [55, 55, 65, 58, 55, 62, 58, 65] : [110, 110, 130, 115, 110, 120, 115, 130];
        const pitch = notes[step % notes.length];
        
        synth.frequency.setValueAtTime(pitch, time);
        
        synthGain.gain.setValueAtTime(0.3, time);
        synthGain.gain.exponentialRampToValueAtTime(0.01, time + stepDuration * 0.8);

        synth.start(time);
        synth.stop(time + stepDuration * 0.8);
      }

      step = (step + 1) % 16;
    };

    // Immediate first step
    playStep();
    synthIntervalRef.current = setInterval(playStep, stepDuration * 1000);
  };

  const stopSynthesizedBeat = () => {
    if (synthIntervalRef.current) {
      clearInterval(synthIntervalRef.current);
      synthIntervalRef.current = null;
    }
    setIsPlaying(false);
  };

  useEffect(() => {
    return () => {
      if (synthIntervalRef.current) clearInterval(synthIntervalRef.current);
      if (audioContextRef.current) audioContextRef.current.close();
    };
  }, []);

  const handleGenerate = () => {
    setGenerating(true);
    setTimeout(() => {
      setGenerating(false);
      setGeneratedBeat({
        title: `AI_${genre}_beat_${bpm}bpm.wav`,
        duration: 8, // seconds
        bpm: bpm,
        genre: genre,
      });
    }, 4500);
  };

  return (
    <div className="animate-in">
      <div className="page-header">
        <h2>
          Voice-To-<span className="gradient-text">Beat</span> Engine
        </h2>
        <p>
          Convert your vocal ideas directly into structured instruments. Whistle a melody, hum a bassline, or beatbox a drum pattern, and watch our neural networks orchestrate a full project around it.
        </p>
      </div>

      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        gap: 24,
        alignItems: "start",
      }}>
        {/* Step 1: Input Audio */}
        <div className="card" style={{ padding: 24 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 20 }}>
            <span style={{
              width: 24, height: 24, borderRadius: "50%",
              backgroundColor: "rgba(255,0,48,0.15)", color: "var(--accent-primary)",
              display: "flex", alignItems: "center", justifySelf: "center", justifyContent: "center",
              fontSize: "0.8rem", fontWeight: 700
            }}>1</span>
            <h3 style={{ fontSize: "1.05rem", fontWeight: 700 }}>Record or Input Vocal Sketch</h3>
          </div>

          <div style={{
            background: "rgba(0,0,0,0.4)",
            border: "1px solid var(--border-color)",
            borderRadius: "var(--radius-md)",
            height: 180,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            padding: 16,
            marginBottom: 20,
            position: "relative",
          }}>
            {recording ? (
              <>
                <canvas ref={canvasRef} width={280} height={80} style={{ width: "100%", height: 80 }} />
                <span style={{ fontSize: "0.75rem", color: "var(--accent-primary)", marginTop: 12, fontWeight: 600, letterSpacing: "0.05em", animation: "pulse 1.5s infinite" }}>
                  RECORDING MIC INPUT...
                </span>
              </>
            ) : audioUrl ? (
              <div style={{ textAlign: "center" }}>
                <div style={{
                  width: 50, height: 50, borderRadius: "50%",
                  backgroundColor: "rgba(255,255,255,0.05)",
                  display: "flex", alignItems: "center", justifyContent: "center",
                  margin: "0 auto 12px"
                }}>
                  <Mic size={24} color="var(--accent-secondary)" />
                </div>
                <p style={{ fontSize: "0.85rem", fontWeight: 600, color: "var(--text-primary)" }}>Vocal Sketch Captured</p>
                <p style={{ fontSize: "0.72rem", color: "var(--text-dim)", marginTop: 4 }}>Ready to transcribe and orchestrate</p>
              </div>
            ) : (
              <div style={{ textAlign: "center" }}>
                <p style={{ fontSize: "0.88rem", color: "var(--text-secondary)" }}>No audio captured yet.</p>
                <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Click record to capture your vocal sketch.</p>
              </div>
            )}
          </div>

          <div style={{ display: "flex", gap: 12 }}>
            {recording ? (
              <button className="btn btn-primary" onClick={stopRecording} style={{ flex: 1, backgroundColor: "var(--accent-primary)" }}>
                <Square size={16} /> Stop Recording
              </button>
            ) : (
              <button className="btn btn-secondary" onClick={startRecording} style={{ flex: 1 }}>
                <Mic size={16} color="var(--accent-primary)" /> Record Sketch
              </button>
            )}
            
            {audioUrl && (
              <button className="btn btn-ghost" onClick={() => setAudioUrl(null)} style={{ color: "var(--error)" }}>
                <Trash2 size={16} />
              </button>
            )}
          </div>
        </div>

        {/* Step 2: Synthesis Config */}
        <div className="card" style={{ padding: 24 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 20 }}>
            <span style={{
              width: 24, height: 24, borderRadius: "50%",
              backgroundColor: "rgba(255,0,48,0.15)", color: "var(--accent-primary)",
              display: "flex", alignItems: "center", justifySelf: "center", justifyContent: "center",
              fontSize: "0.8rem", fontWeight: 700
            }}>2</span>
            <h3 style={{ fontSize: "1.05rem", fontWeight: 700 }}>Orchestral & Synthesis Options</h3>
          </div>

          {/* Instrument Target */}
          <div style={{ marginBottom: 16 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Orchestral Instrument
            </label>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              {[
                { id: "synth", label: "Synth Bass" },
                { id: "piano", label: "Grand Piano" },
                { id: "drums", label: "808 Drums Only" },
                { id: "ambient", label: "Ambient Pad" },
              ].map(inst => (
                <button
                  key={inst.id}
                  className={`btn ${instrument === inst.id ? "btn-primary" : "btn-secondary"}`}
                  onClick={() => setInstrument(inst.id)}
                  style={{ fontSize: "0.8rem", padding: "8px 12px" }}
                >
                  {inst.label}
                </button>
              ))}
            </div>
          </div>

          {/* Genre target */}
          <div style={{ marginBottom: 16 }}>
            <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase", display: "block", marginBottom: 8 }}>
              Target Genre Aesthetics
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
              <option value="trap">Dark Trap / Hip Hop</option>
              <option value="lofi">Chill Lo-Fi Hip Hop</option>
              <option value="synthwave">80s Retro Synthwave</option>
              <option value="techno">Underground Techno</option>
            </select>
          </div>

          {/* BPM Slider */}
          <div style={{ marginBottom: 20 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <label style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700, textTransform: "uppercase" }}>Tempo (BPM)</label>
              <span className="mono" style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--accent-primary)" }}>{bpm} BPM</span>
            </div>
            <input
              type="range"
              min={70}
              max={160}
              value={bpm}
              onChange={(e) => setBpm(Number(e.target.value))}
              style={{
                width: "100%",
                accentColor: "var(--accent-primary)",
                background: "var(--bg-secondary)",
                height: 4,
                borderRadius: 2,
              }}
            />
          </div>

          <button
            className="btn btn-primary"
            disabled={!audioUrl || generating}
            onClick={handleGenerate}
            style={{ width: "100%" }}
          >
            <Sparkles size={16} />
            {generating ? "Synthesizing Orchestration..." : "Synthesize Orchestrated Beat"}
          </button>
        </div>
      </div>

      {/* Result Section */}
      {(generating || generatedBeat) && (
        <div className="card" style={{ marginTop: 24, padding: 24, border: "1px solid rgba(255, 0, 48, 0.2)" }}>
          <h3 className="section-label" style={{ marginBottom: 16 }}>Synthesizer Result</h3>

          {generating ? (
            <div style={{ textAlign: "center", padding: "20px 0" }}>
              <div className="spinner spinner-lg" style={{ margin: "0 auto 16px" }} />
              <p style={{ fontSize: "0.88rem", fontWeight: 600 }}>Analyzing Pitch Transcripts...</p>
              <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: 4 }}>Aligning vocal transients with high-fidelity sound synthesis models.</p>
            </div>
          ) : (
            <div style={{ display: "flex", alignItems: "center", gap: 20, flexWrap: "wrap" }}>
              <div style={{
                width: 48, height: 48, borderRadius: "50%",
                backgroundColor: "rgba(255, 0, 48, 0.1)",
                display: "flex", alignItems: "center", justifyContent: "center",
                cursor: "pointer"
              }} onClick={playSynthesizedBeat}>
                {isPlaying ? <Square size={20} color="var(--accent-primary)" /> : <Play size={20} color="var(--accent-primary)" style={{ marginLeft: 3 }} />}
              </div>
              <div style={{ flex: 1, minWidth: 200 }}>
                <p style={{ fontSize: "0.9rem", fontWeight: 700 }}>{generatedBeat.title}</p>
                <p style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 2 }}>
                  {generatedBeat.bpm} BPM • {generatedBeat.genre.toUpperCase()} • Generated via Neural Synth
                </p>
              </div>
              <div style={{ display: "flex", gap: 12 }}>
                <a
                  href="#"
                  className="btn btn-secondary btn-sm"
                  onClick={(e) => { e.preventDefault(); alert("Mock download initiated."); }}
                >
                  <Download size={14} /> Download WAV
                </a>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
