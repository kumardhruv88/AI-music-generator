import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  ArrowUpRight,
  AudioLines,
  BarChart2,
  Disc3,
  Flame,
  LayoutDashboard,
  MessageSquare,
  Mic,
  RefreshCw,
  Sliders,
  UploadCloud,
  Wand2,
} from 'lucide-react';
import {
  scrollToId,
  spotlight,
  useCountUp,
  useReveal,
  useScrollEffects,
  useSmoothScroll,
} from './motion';
import './landing.css';

const img = (name) => `/landing/${name}.webp`;

const TICKER = [
  'Beat tracking', 'Key & Camelot', 'LUFS mastering', 'Beat-matched transitions',
  'Prompt-to-beat', 'AI lyrics', 'Song recognition', 'Stem separation', 'Voice studio',
];

const STEPS = [
  {
    n: '01', title: 'Bring your sound', image: 'headphones', page: 'upload', cta: 'Upload audio',
    body: 'Drop in WAV, MP3, FLAC or M4A, record straight from your mic, or search for a song. Every file lands in one library.',
  },
  {
    n: '02', title: 'Let the AI listen', image: 'console', page: 'analyze', cta: 'Analyze a track',
    body: 'Tempo, beat grid, downbeats, musical key, Camelot code and loudness, measured in about a second.',
  },
  {
    n: '03', title: 'Create something new', image: 'synth', page: 'generate', cta: 'Generate a beat',
    body: 'Describe a beat and hear it, write lyrics that fit your BPM and mood, or blend two tracks with a beat-matched transition.',
  },
  {
    n: '04', title: 'Master and share', image: 'deck', page: 'mix', cta: 'Build a mix',
    body: 'Every render is mastered to −14 LUFS with a −1 dBTP ceiling, ready for streaming, and downloads as WAV.',
  },
];

const LAB = [
  {
    n: '01', title: 'Voice-to-Beat', image: 'condenser', page: 'voice-to-beat', icon: Mic,
    body: 'Hum a melody or beatbox a groove. The AI turns your sketch into a full arrangement.',
  },
  {
    n: '02', title: 'Style Transfer', image: 'stylus', page: 'style-transfer', icon: Flame,
    body: 'Re-imagine a track in another genre while it keeps its melody and structure.',
  },
  {
    n: '03', title: 'Rhythm-Aligned Lyrics', image: 'gold-mic', page: 'lyrics', icon: MessageSquare,
    body: 'Verses, hooks and rhymes written to your tempo and mood, with guardrails built in.',
  },
  {
    n: '04', title: 'Neural Remix', image: 'vinyl', page: 'remix', icon: RefreshCw,
    body: 'Split a song into drums, bass, vocals and melody, then rebuild it as something new.',
  },
];

const PROMPT = 'dark trap beat, 140 BPM, sliding 808s, eerie bells';

function Serif({ children }) {
  return <em className="lx-serif">{children}</em>;
}

function SectionHead({ tag, children, desc, align = 'left' }) {
  return (
    <header className={`lx-head lx-head--${align}`}>
      <span className="lx-tag" data-reveal>{tag}</span>
      <h2 className="lx-title" data-reveal style={{ '--d': '80ms' }}>{children}</h2>
      {desc && <p className="lx-desc" data-reveal style={{ '--d': '160ms' }}>{desc}</p>}
    </header>
  );
}

function Photo({ name, speed = 0.08, alt = '' }) {
  return (
    <div className="lx-photo">
      <img src={img(name)} alt={alt} loading="lazy" decoding="async" data-parallax={speed || undefined} />
    </div>
  );
}

function Stat({ to, decimals = 0, prefix = '', suffix, label, delay }) {
  const [ref, value] = useCountUp(to, { decimals });
  return (
    <div className="lx-stat" data-reveal style={{ '--d': delay }}>
      <div className="lx-stat-value" ref={ref}>
        {prefix}{value}<span>{suffix}</span>
      </div>
      <div className="lx-stat-label">{label}</div>
    </div>
  );
}

function Waveform({ bars = 56 }) {
  return (
    <div className="lx-wave" aria-hidden="true">
      {Array.from({ length: bars }, (_, i) => (
        <i key={i} style={{ '--h': `${18 + Math.abs(Math.sin(i * 0.55) * 62 + Math.sin(i * 1.7) * 18)}%`, '--i': i }} />
      ))}
    </div>
  );
}

function TypedPrompt() {
  const [count, setCount] = useState(0);
  useEffect(() => {
    const delay = count < PROMPT.length ? 55 : 2600;
    const t = setTimeout(() => setCount(count < PROMPT.length ? count + 1 : 0), delay);
    return () => clearTimeout(t);
  }, [count]);
  return (
    <div className="lx-prompt">
      <span className="lx-prompt-label">prompt</span>
      <span>{PROMPT.slice(0, count)}</span>
      <b className="lx-caret" />
    </div>
  );
}

function BentoCard({ className = '', image, icon: Icon, kicker, title, body, cta, onClick, children, delay }) {
  return (
    <div className={`lx-bento-cell ${className}`} data-reveal style={{ '--d': delay }}>
    <article className="lx-bento" onPointerMove={spotlight}>
      {image && <Photo name={image} speed={0.05} />}
      <div className="lx-bento-glow" />
      <div className="lx-bento-visual">{children}</div>
      <div className="lx-bento-body">
        <div className="lx-bento-kicker"><Icon size={15} /> {kicker}</div>
        <h3>{title}</h3>
        <p>{body}</p>
        <button className="lx-link" onClick={onClick}>
          {cta} <ArrowRight size={14} />
        </button>
      </div>
    </article>
    </div>
  );
}

export default function LandingSections({ onEnter }) {
  const rootRef = useRef(null);
  const labRef = useRef(null);
  const trackRef = useRef(null);
  const barRef = useRef(null);
  const [activeStep, setActiveStep] = useState(0);
  const [labHeight, setLabHeight] = useState(null);

  useSmoothScroll();
  useReveal(rootRef);

  // Pinned horizontal AI-lab: the section is as tall as the track is wide.
  useEffect(() => {
    const measure = () => {
      const track = trackRef.current;
      const pinned = window.innerWidth > 900 &&
        !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (!track || !pinned) {
        setLabHeight(null);
        return;
      }
      const overflow = track.scrollWidth - window.innerWidth;
      setLabHeight(window.innerHeight + Math.max(0, overflow));
    };
    measure();
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, []);

  const onFrame = useCallback((vh) => {
    const lab = labRef.current;
    const track = trackRef.current;
    if (!lab || !track) return;
    if (!lab.classList.contains('is-pinned')) {
      track.style.transform = '';
      return;
    }
    const rect = lab.getBoundingClientRect();
    const span = lab.offsetHeight - vh;
    const p = span > 0 ? Math.min(1, Math.max(0, -rect.top / span)) : 0;
    const overflow = track.scrollWidth - window.innerWidth;
    track.style.transform = `translate3d(${(-p * overflow).toFixed(1)}px, 0, 0)`;
    if (barRef.current) barRef.current.style.transform = `scaleX(${p.toFixed(4)})`;
  }, []);
  useScrollEffects(rootRef, onFrame);

  // Which guide step sits in the middle of the screen.
  useEffect(() => {
    const steps = rootRef.current?.querySelectorAll('[data-step]');
    if (!steps?.length) return undefined;
    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => {
        if (e.isIntersecting) setActiveStep(Number(e.target.dataset.step));
      }),
      { rootMargin: '-45% 0px -45% 0px' },
    );
    steps.forEach((s) => io.observe(s));
    return () => io.disconnect();
  }, []);

  return (
    <div className="lx" ref={rootRef}>
      {/* ── Ticker ─────────────────────────────────────────────── */}
      <div className="lx-ticker" aria-hidden="true">
        {[0, 1].map((row) => (
          <div key={row} className={`lx-ticker-row ${row ? 'lx-ticker-row--rev' : ''}`}>
            {[0, 1].map((copy) => (
              <div key={copy} className="lx-ticker-set">
                {TICKER.map((t) => (
                  <span key={t}>{t}<i>✦</i></span>
                ))}
              </div>
            ))}
          </div>
        ))}
      </div>

      {/* ── Overview ───────────────────────────────────────────── */}
      <section id="dashboard-section" className="lx-section lx-overview">
        <div className="lx-wrap lx-overview-grid">
          <div className="lx-overview-copy">
            <SectionHead
              tag="01 — Overview"
              desc="Upload, analyze, generate, mix and master in one workspace. Every tool shares the same library, so a beat you make can be analyzed, written over and mixed in minutes."
            >
              One studio for <Serif>every</Serif> stage of the track
            </SectionHead>
            <div className="lx-actions" data-reveal style={{ '--d': '240ms' }}>
              <button className="lx-btn lx-btn--solid" onClick={() => onEnter('dashboard')}>
                <LayoutDashboard size={16} /> Open dashboard
              </button>
              <button className="lx-btn lx-btn--ghost" onClick={() => scrollToId('guide-section')}>
                See how it works <ArrowRight size={16} />
              </button>
            </div>
          </div>

          <div className="lx-console" data-reveal="zoom" style={{ '--d': '120ms' }}>
            <Photo name="controller" speed={0.1} alt="Hands on a DJ controller" />
            <div className="lx-console-panel">
              <div className="lx-console-top">
                <span className="lx-live"><i /> Analyzing</span>
                <span className="lx-mono">midnight_drive.wav</span>
              </div>
              <Waveform />
              <dl className="lx-readouts">
                <div><dt>Tempo</dt><dd>124.0 <small>BPM</small></dd></div>
                <div><dt>Key</dt><dd>A min <small>8A</small></dd></div>
                <div><dt>Loudness</dt><dd>−14.0 <small>LUFS</small></dd></div>
                <div><dt>Energy</dt><dd>High</dd></div>
              </dl>
            </div>
            <span className="lx-chip lx-chip--a"><Disc3 size={13} /> Beat grid locked</span>
            <span className="lx-chip lx-chip--b"><AudioLines size={13} /> Camelot 8A → 9A</span>
          </div>
        </div>

        <div className="lx-wrap lx-stats">
          <Stat to={0.9} decimals={1} suffix="s" label="average time to analyze a track" delay="0ms" />
          <Stat to={24} suffix=" keys" label="detected and mapped to the Camelot wheel" delay="90ms" />
          <Stat to={14} prefix="−" suffix=" LUFS" label="streaming-ready loudness on every render" delay="180ms" />
          <Stat to={10} suffix="s" label="of audio is enough to identify a song" delay="270ms" />
        </div>
      </section>

      {/* ── Guide ──────────────────────────────────────────────── */}
      <section id="guide-section" className="lx-section lx-guide">
        <div className="lx-wrap">
          <SectionHead tag="02 — How it works" align="center" desc="Four steps from a rough idea to a mastered track. Pick any step to start there.">
            From a hum to a <Serif>finished</Serif> mix
          </SectionHead>

          <div className="lx-guide-grid">
            <div className="lx-guide-stage">
              <div className="lx-guide-frame">
                {STEPS.map((s, i) => (
                  <img
                    key={s.n}
                    src={img(s.image)}
                    alt=""
                    loading="lazy"
                    className={i === activeStep ? 'is-active' : ''}
                  />
                ))}
                <div className="lx-guide-num" key={activeStep}>{STEPS[activeStep].n}</div>
                <div className="lx-guide-dots">
                  {STEPS.map((s, i) => <i key={s.n} className={i <= activeStep ? 'on' : ''} />)}
                </div>
              </div>
            </div>

            <ol className="lx-steps">
              {STEPS.map((s, i) => (
                <li
                  key={s.n}
                  data-step={i}
                  className={`lx-step ${i === activeStep ? 'is-active' : ''}`}
                >
                  <span className="lx-step-n">{s.n}</span>
                  <div>
                    <h3>{s.title}</h3>
                    <p>{s.body}</p>
                    <button className="lx-link" onClick={() => onEnter(s.page)}>
                      {s.cta} <ArrowRight size={14} />
                    </button>
                  </div>
                </li>
              ))}
            </ol>
          </div>
        </div>
      </section>

      {/* ── Features bento ─────────────────────────────────────── */}
      <section id="features-section" className="lx-section lx-features">
        <div className="lx-wrap">
          <SectionHead
            tag="03 — Capabilities"
            desc="The core tools behind every session: read a track, make a beat, blend two songs and name anything that is playing."
          >
            The core <Serif>production</Serif> suite
          </SectionHead>

          <div className="lx-bento-grid">
            <BentoCard
              className="lx-b-analyze"
              image="console"
              icon={BarChart2}
              kicker="Analysis engine"
              title="Hear what the track is made of"
              body="Beat tracking with downbeats, key detection with Camelot codes, LUFS loudness and an energy rating, cached so a second look is instant."
              cta="Analyze audio"
              onClick={() => onEnter('analyze')}
              delay="0ms"
            >
              <div className="lx-spectrum" aria-hidden="true">
                {Array.from({ length: 32 }, (_, i) => <i key={i} style={{ '--i': i }} />)}
              </div>
              <div className="lx-tags">
                <span>128.0 BPM</span><span>F♯ min · 11A</span><span>−9.8 LUFS</span>
              </div>
            </BentoCard>

            <BentoCard
              className="lx-b-mix"
              image="deck"
              icon={Sliders}
              kicker="Mix engine"
              title="Transitions a DJ would sign off on"
              body="Tempo-matched overlaps on phrase boundaries, a bass swap mid-blend, key-aware transition lengths and a mastered result."
              cta="Create a mix"
              onClick={() => onEnter('mix')}
              delay="90ms"
            >
              <div className="lx-vinyl" aria-hidden="true"><i /></div>
            </BentoCard>

            <BentoCard
              className="lx-b-gen"
              image="synth"
              icon={Wand2}
              kicker="Prompt-to-beat"
              title="Type it. Hear it."
              body="Describe a genre, tempo and mood and get a full instrumental back, with or without your lyrics."
              cta="Generate beats"
              onClick={() => onEnter('generate')}
              delay="0ms"
            >
              <TypedPrompt />
            </BentoCard>

            <BentoCard
              className="lx-b-shazam"
              image="listener"
              icon={Mic}
              kicker="Recognition"
              title="Name that song"
              body="Hold up your mic for a few seconds to get title, artist, album and links."
              cta="Listen now"
              onClick={() => onEnter('shazam')}
              delay="90ms"
            >
              <div className="lx-pulse" aria-hidden="true"><i /><i /><i /><Mic size={20} /></div>
            </BentoCard>

            <BentoCard
              className="lx-b-upload"
              icon={UploadCloud}
              kicker="Library"
              title="Hi-fi uploads"
              body="Lossless and compressed formats, validated on the way in."
              cta="Open uploads"
              onClick={() => onEnter('upload')}
              delay="180ms"
            >
              <div className="lx-formats" aria-hidden="true">
                {['WAV', 'FLAC', 'MP3', 'M4A'].map((f, i) => <span key={f} style={{ '--i': i }}>{f}</span>)}
              </div>
            </BentoCard>
          </div>
        </div>
      </section>

      {/* ── AI Lab: pinned horizontal scroll ───────────────────── */}
      <section
        id="ai-lab-section"
        ref={labRef}
        className={`lx-lab ${labHeight ? 'is-pinned' : ''}`}
        style={labHeight ? { height: labHeight } : undefined}
      >
        <div className="lx-lab-sticky">
          <div className="lx-lab-track" ref={trackRef}>
            <div className="lx-lab-intro">
              <SectionHead
                tag="04 — AI Lab"
                desc="Experimental pipelines that push past the basics: sing it, restyle it, write it, rebuild it."
              >
                The <Serif>innovation</Serif> lab
              </SectionHead>
            </div>
            {LAB.map(({ icon: Icon, ...card }) => (
              <article key={card.n} className="lx-lab-card" onPointerMove={spotlight}>
                <Photo name={card.image} speed={0} />
                <div className="lx-lab-shade" />
                <span className="lx-lab-n">{card.n}</span>
                <div className="lx-lab-body">
                  <span className="lx-lab-icon"><Icon size={18} /></span>
                  <h3>{card.title}</h3>
                  <p>{card.body}</p>
                  <button className="lx-btn lx-btn--ghost lx-btn--sm" onClick={() => onEnter(card.page)}>
                    Open <ArrowUpRight size={15} />
                  </button>
                </div>
              </article>
            ))}
          </div>
          <div className="lx-lab-progress"><i ref={barRef} /></div>
        </div>
      </section>

      {/* ── Closing CTA ────────────────────────────────────────── */}
      <section className="lx-cta">
        <Photo name="crowd" speed={0.18} />
        <div className="lx-cta-shade" />
        <div className="lx-wrap lx-cta-inner">
          <span className="lx-tag" data-reveal>Ready when you are</span>
          <h2 className="lx-cta-title" data-reveal style={{ '--d': '80ms' }}>
            Your next track <Serif>starts</Serif> here
          </h2>
          <div className="lx-actions lx-actions--center" data-reveal style={{ '--d': '160ms' }}>
            <button className="lx-btn lx-btn--solid lx-btn--lg" onClick={() => onEnter('dashboard')}>
              Launch studio <ArrowRight size={18} />
            </button>
          </div>
        </div>
        <div className="lx-eq" aria-hidden="true">
          {Array.from({ length: 64 }, (_, i) => <i key={i} style={{ '--i': i }} />)}
        </div>
      </section>

      {/* ── Footer ─────────────────────────────────────────────── */}
      <footer className="landing-footer">
        <div className="landing-footer-content">
          <div className="landing-footer-grid">
            <div className="landing-footer-brand">
              <h3>AutoMix <span>AI</span></h3>
              <p>
                AI-powered music generation, mixing and analysis for creators, engineers and digital artists.
              </p>
            </div>

            <div className="landing-footer-links">
              <h4>Explore</h4>
              <ul>
                <li><button onClick={() => scrollToId('dashboard-section')}>Overview</button></li>
                <li><button onClick={() => scrollToId('guide-section')}>How it works</button></li>
                <li><button onClick={() => scrollToId('features-section')}>Features</button></li>
                <li><button onClick={() => scrollToId('ai-lab-section')}>AI Lab</button></li>
              </ul>
            </div>

            <div className="landing-footer-links">
              <h4>Built with</h4>
              <ul>
                <li><a href="https://fastapi.tiangolo.com/" target="_blank" rel="noreferrer">FastAPI</a></li>
                <li><a href="https://groq.com/" target="_blank" rel="noreferrer">Groq LLMs</a></li>
                <li><a href="https://github.com/ace-step/ACE-Step" target="_blank" rel="noreferrer">ACE-Step</a></li>
                <li><a href="https://react.dev/" target="_blank" rel="noreferrer">React 19 & Fiber</a></li>
              </ul>
            </div>
          </div>

          <div className="landing-footer-bottom">
            <p>&copy; {new Date().getFullYear()} AutoMixAI. All rights reserved.</p>
            <p>Crimson / Matte Jet Edition</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
