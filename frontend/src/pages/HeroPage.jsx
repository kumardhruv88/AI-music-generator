import { Canvas, useFrame } from '@react-three/fiber';
import { useAspect, useTexture } from '@react-three/drei';
import { useMemo, useRef, useState, useEffect } from 'react';
import * as THREE from 'three';
import {
  LayoutDashboard,
  UploadCloud,
  BarChart2,
  Sliders,
  Wand2,
  Mic,
  Flame,
  MessageSquare,
  RefreshCw,
  Sparkles,
  Headphones,
  ArrowRight
} from "lucide-react";

const TEXTUREMAP = { src: 'https://i.postimg.cc/XYwvXN8D/img-4.png' };
const DEPTHMAP = { src: 'https://i.postimg.cc/2SHKQh2q/raw-4.webp' };

const WIDTH = 300;
const HEIGHT = 300;

const Scene = () => {
  const [rawMap, depthMap] = useTexture([TEXTUREMAP.src, DEPTHMAP.src]);
  const meshRef = useRef(null);
  const visible = !!(rawMap && depthMap);
  const progressRef = useRef(0);

  const material = useMemo(() => {
    return new THREE.ShaderMaterial({
      uniforms: {
        uTexture: { value: rawMap },
        uDepthMap: { value: depthMap },
        uPointer: { value: new THREE.Vector2(0, 0) },
        uProgress: { value: 0 },
        uOpacity: { value: 0 },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform sampler2D uTexture;
        uniform sampler2D uDepthMap;
        uniform vec2 uPointer;
        uniform float uProgress;
        uniform float uOpacity;
        varying vec2 vUv;

        void main() {
          float depth = texture2D(uDepthMap, vUv).r;
          vec2 offset = depth * uPointer * 0.01;
          vec4 tex = texture2D(uTexture, vUv + offset);

          // Red scanning dot effect
          float aspect = 1.0;
          vec2 tUv = vec2(vUv.x * aspect, vUv.y);
          vec2 tiling = vec2(80.0);
          vec2 tiledUv = mod(tUv * tiling, 2.0) - 1.0;
          float dist = length(tiledUv);
          float dot = smoothstep(0.5, 0.49, dist) * 0.5;

          float flow = 1.0 - smoothstep(0.0, 0.025, abs(depth - uProgress));
          vec3 mask = dot * flow * vec3(8.0, 0.0, 0.0);

          // Blend screen
          vec3 result = 1.0 - (1.0 - tex.rgb) * (1.0 - mask);

          gl_FragColor = vec4(result, uOpacity);
        }
      `,
      transparent: true,
    });
  }, [rawMap, depthMap]);

  const [w, h] = useAspect(WIDTH, HEIGHT);

  useFrame(({ clock, pointer }) => {
    if (meshRef.current && meshRef.current.material) {
      const mat = meshRef.current.material;
      progressRef.current = Math.sin(clock.getElapsedTime() * 0.5) * 0.5 + 0.5;
      mat.uniforms.uProgress.value = progressRef.current;
      mat.uniforms.uPointer.value.set(pointer.x, pointer.y);

      const currentOpacity = mat.uniforms.uOpacity.value;
      mat.uniforms.uOpacity.value = THREE.MathUtils.lerp(
        currentOpacity,
        visible ? 1 : 0,
        0.05
      );
    }
  });

  const scaleFactor = 0.40;
  return (
    <mesh ref={meshRef} scale={[w * scaleFactor, h * scaleFactor, 1]} material={material}>
      <planeGeometry />
    </mesh>
  );
};

const ScanLineOverlay = () => {
  return (
    <div style={{
      position: 'absolute',
      inset: 0,
      pointerEvents: 'none',
      zIndex: 5,
      background: 'radial-gradient(ellipse at center, transparent 40%, rgba(0,0,0,0.7) 100%)',
    }}>
      {/* Horizontal scan line */}
      <div style={{
        position: 'absolute',
        left: 0,
        right: 0,
        height: '2px',
        background: 'linear-gradient(90deg, transparent 0%, rgba(229,57,53,0.35) 50%, transparent 100%)',
        animation: 'scanDown 4s linear infinite',
        boxShadow: '0 0 10px rgba(229,57,53,0.15)',
      }} />
    </div>
  );
};

export default function HeroPage({ onEnter }) {
  const titleWords = 'AUTOMIX AI'.split(' ');
  const subtitle = 'AI-POWERED MUSIC PRODUCTION FOR THE NEXT GENERATION.';
  const [visibleWords, setVisibleWords] = useState(0);
  const [subtitleVisible, setSubtitleVisible] = useState(false);
  const [lineVisible, setLineVisible] = useState(false);

  useEffect(() => {
    if (visibleWords < titleWords.length) {
      const timeout = setTimeout(() => setVisibleWords(visibleWords + 1), 600);
      return () => clearTimeout(timeout);
    } else {
      const t1 = setTimeout(() => setSubtitleVisible(true), 600);
      const t2 = setTimeout(() => setLineVisible(true), 1000);
      return () => { clearTimeout(t1); clearTimeout(t2); };
    }
  }, [visibleWords, titleWords.length]);

  const scrollToSection = (id) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' });
    }
  };

  return (
    <div className="hero-wrapper">
      {/* Background 3D Canvas */}
      <div className="hero-canvas-container">
        <Canvas
          flat
          camera={{ position: [0, 0, 5], fov: 50 }}
          style={{ background: '#000' }}
          gl={{ antialias: true, alpha: false }}
        >
          <Scene />
        </Canvas>
      </div>

      {/* Overlay Scan effect */}
      <ScanLineOverlay />

      {/* Scrollable page layout */}
      <div className="hero-scroll-container">
        {/* Sticky Header Navbar */}
        <header className="hero-navbar">
          <div className="hero-navbar-brand">
            <Headphones size={18} />
            AutoMix <span>AI</span>
          </div>

          <div className="hero-navbar-links">
            <button className="hero-navbar-link" onClick={() => scrollToSection('dashboard-section')}>
              Dashboard
            </button>
            <button className="hero-navbar-link" onClick={() => scrollToSection('features-section')}>
              Features
            </button>
            <button className="hero-navbar-link" onClick={() => scrollToSection('ai-lab-section')}>
              AI Lab
            </button>
          </div>

          <button className="hero-navbar-cta" onClick={() => onEnter('dashboard')}>
            Launch Studio
          </button>
        </header>

        {/* First Fold: Hero Landing */}
        <section className="hero-fold">
          <div className="hero-overlay">
            <h1 className="hero-title">
              {titleWords.map((word, index) => (
                <span
                  key={index}
                  className={`word ${index < visibleWords ? 'visible' : ''}`}
                  style={{ animationDelay: `${index * 0.15}s` }}
                >
                  {word}
                </span>
              ))}
            </h1>

            <p className={`hero-subtitle ${subtitleVisible ? 'visible' : ''}`}>
              {subtitle}
            </p>

            <div className={`hero-accent-line ${lineVisible ? 'visible' : ''}`} />
          </div>

          <button className="hero-center-cta" onClick={() => onEnter('dashboard')}>
            Enter Studio
            <span className="explore-arrow">
              <svg width="18" height="18" viewBox="0 0 22 22" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M6 9L11 14L16 9" stroke="white" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </span>
          </button>
        </section>

        {/* Overview Section */}
        <section id="dashboard-section" className="landing-section">
          <div className="landing-section-content">
            <div className="landing-section-header">
              <span className="landing-section-tag">Overview</span>
              <h2 className="landing-section-title">Platform Dashboard</h2>
              <p className="landing-section-desc">
                The centralized command center for your audio assets. Track uploads, review telemetry, orchestrate continuous mixes, and coordinate AI pipelines in one streamlined workspace.
              </p>
            </div>

            <div className="landing-grid">
              <div className="landing-card">
                <div className="landing-card-icon">
                  <LayoutDashboard size={20} />
                </div>
                <h3 className="landing-card-title">Unified Workspace</h3>
                <p className="landing-card-desc">
                  An integrated dashboard tracking your entire workflow from initial upload to final mastered mix. See your project telemetry and processing stages in real-time.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('dashboard')}>
                  Open Dashboard <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <Sparkles size={20} />
                </div>
                <h3 className="landing-card-title">Telemetry & Teleports</h3>
                <p className="landing-card-desc">
                  Instantly jump between editing stems, reviewing wave spectral peaks, training custom beats, or generating lyric drafts. Designed for rapid iteration.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('dashboard')}>
                  Launch Studio <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </div>
        </section>

        {/* Features Showcase Section */}
        <section id="features-section" className="landing-section">
          <div className="landing-section-content">
            <div className="landing-section-header">
              <span className="landing-section-tag">Capabilities</span>
              <h2 className="landing-section-title">Core Production Suite</h2>
              <p className="landing-section-desc">
                A robust suite of automated music production features. Import tracks, extract metadata, create seamless beat-synced mixes, and construct custom rhythm assets.
              </p>
            </div>

            <div className="landing-grid">
              <div className="landing-card">
                <div className="landing-card-icon">
                  <UploadCloud size={20} />
                </div>
                <h3 className="landing-card-title">High-Fi Audio Uploads</h3>
                <p className="landing-card-desc">
                  Import multi-format audio files (WAV, MP3, FLAC, M4A). Build your local library with automatic format validation and metadata parsing.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('upload')}>
                  Open Uploads <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <BarChart2 size={20} />
                </div>
                <h3 className="landing-card-title">AI Analysis Engine</h3>
                <p className="landing-card-desc">
                  Deep acoustic analysis. Extract tempo, keys, scale, genre classifications, moods, and vocal structures using trained Wav2Vec2 and librosa models.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('analyze')}>
                  Analyze Audio <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <Sliders size={20} />
                </div>
                <h3 className="landing-card-title">Continuous Mix Engine</h3>
                <p className="landing-card-desc">
                  Orchestrate professional DJ mixes. Automate beat-sync transitions, apply high/low pass filters, crossfaders, and run LUFS mastering for final delivery.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('mix')}>
                  Create Mix <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <Wand2 size={20} />
                </div>
                <h3 className="landing-card-title">Prompt-to-Beat Gen</h3>
                <p className="landing-card-desc">
                  Synthesize unique rhythms, loops, and backing instrumentation from text descriptions using StableAudio fine-tuned architectures.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('generate')}>
                  Generate Beats <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <Mic size={20} />
                </div>
                <h3 className="landing-card-title">Shazam AI Recognition</h3>
                <p className="landing-card-desc">
                  Identify playing tracks instantly. Record short snippets from your microphone to lookup fingerprints in our reference databases.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('shazam')}>
                  Listen Now <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </div>
        </section>

        {/* AI Lab Showcase Section */}
        <section id="ai-lab-section" className="landing-section">
          <div className="landing-section-content">
            <div className="landing-section-header">
              <span className="landing-section-tag">Tier 4 Research</span>
              <h2 className="landing-section-title">AI Innovation Lab</h2>
              <p className="landing-section-desc">
                Experimental audio pipelines pushing the boundaries of neural synthesis. Turn vocal sketches into full tracks, re-stylize projects, and draft aligned lyrics.
              </p>
            </div>

            <div className="landing-grid">
              <div className="landing-card">
                <div className="landing-card-icon">
                  <Mic size={20} />
                </div>
                <h3 className="landing-card-title">Voice-To-Beat</h3>
                <p className="landing-card-desc">
                  Record a hummed melody, a beatbox pattern, or a vocal sketch and watch the AI translate it into a fully orchestrated MIDI/drum arrangement.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('voice-to-beat')}>
                  Open Voice-to-Beat <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <Flame size={20} />
                </div>
                <h3 className="landing-card-title">Acoustic Style Transfer</h3>
                <p className="landing-card-desc">
                  Apply signature mix profiles, balance structures, and compression curves of legendary producers directly onto your raw audio tracks.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('style-transfer')}>
                  Transfer Style <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <MessageSquare size={20} />
                </div>
                <h3 className="landing-card-title">Rhythm-Aligned Lyrics</h3>
                <p className="landing-card-desc">
                  Synthesize tempo-aware verses, rhymes, and song hooks. Aligns output structural cadences to your track's BPM and mood telemetry.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('lyrics')}>
                  Generate Lyrics <ArrowRight size={14} />
                </button>
              </div>

              <div className="landing-card">
                <div className="landing-card-icon">
                  <RefreshCw size={20} />
                </div>
                <h3 className="landing-card-title">Neural Remix Engine</h3>
                <p className="landing-card-desc">
                  Deconstruct uploads into individual stems (drums, bass, vocals, melodies) and synthesize a completely re-imagined variation.
                </p>
                <button className="landing-card-action" onClick={() => onEnter('remix')}>
                  Remix Track <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </div>
        </section>

        {/* Footer */}
        <footer className="landing-footer">
          <div className="landing-footer-content">
            <div className="landing-footer-grid">
              <div className="landing-footer-brand">
                <h3>AutoMix <span>AI</span></h3>
                <p>
                  Next-generation AI-powered audio generation, mixing, and analysis platform for creators, engineers, and digital artists.
                </p>
              </div>

              <div className="landing-footer-links">
                <h4>Navigation</h4>
                <ul>
                  <li><button onClick={() => scrollToSection('dashboard-section')}>Dashboard</button></li>
                  <li><button onClick={() => scrollToSection('features-section')}>Features</button></li>
                  <li><button onClick={() => scrollToSection('ai-lab-section')}>AI Lab</button></li>
                </ul>
              </div>

              <div className="landing-footer-links">
                <h4>Tech Stack</h4>
                <ul>
                  <li><a href="https://librosa.org/" target="_blank" rel="noreferrer">Librosa HPSS</a></li>
                  <li><a href="https://fastapi.tiangolo.com/" target="_blank" rel="noreferrer">FastAPI Server</a></li>
                  <li><a href="https://react.dev/" target="_blank" rel="noreferrer">React 19 & Fiber</a></li>
                </ul>
              </div>
            </div>

            <div className="landing-footer-bottom">
              <p>&copy; {new Date().getFullYear()} AutoMixAI. All rights reserved.</p>
              <p>Futuristic Crimson / Matte Jet Edition</p>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
}
