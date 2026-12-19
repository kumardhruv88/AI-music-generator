import { Canvas, useFrame } from '@react-three/fiber';
import { useAspect, useTexture } from '@react-three/drei';
import { useMemo, useRef, useState, useEffect } from 'react';
import * as THREE from 'three';
import { Headphones, Menu, X } from "lucide-react";
import LandingSections from './landing/LandingSections';
import { scrollToId } from './landing/motion';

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

  const [menuOpen, setMenuOpen] = useState(false);
  const scrollToSection = (id) => {
    setMenuOpen(false);
    scrollToId(id);
  };

  useEffect(() => {
    document.body.style.overflow = menuOpen ? 'hidden' : '';
    return () => { document.body.style.overflow = ''; };
  }, [menuOpen]);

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

          <button
            className="hero-navbar-toggle"
            aria-label={menuOpen ? 'Close menu' : 'Open menu'}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((o) => !o)}
          >
            {menuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </header>

        <nav className={`hero-mobile-menu ${menuOpen ? 'open' : ''}`} aria-hidden={!menuOpen}>
          {[
            ['dashboard-section', 'Overview'],
            ['guide-section', 'How it works'],
            ['features-section', 'Features'],
            ['ai-lab-section', 'AI Lab'],
          ].map(([id, label], i) => (
            <button
              key={id}
              className="hero-mobile-link"
              style={{ transitionDelay: menuOpen ? `${80 + i * 60}ms` : '0ms' }}
              onClick={() => scrollToSection(id)}
              tabIndex={menuOpen ? 0 : -1}
            >
              <span>0{i + 1}</span>{label}
            </button>
          ))}
          <button
            className="hero-mobile-cta"
            onClick={() => onEnter('dashboard')}
            tabIndex={menuOpen ? 0 : -1}
          >
            Launch Studio
          </button>
        </nav>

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

        <LandingSections onEnter={onEnter} />
      </div>
    </div>
  );
}
