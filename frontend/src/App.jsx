import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  UploadCloud,
  BarChart2,
  Sliders,
  Wand2,
  Mic,
  Music,
  Sparkles,
  Menu,
  X,
  Flame,
  MessageSquare,
  RefreshCw,
  LogOut,
  Headphones,
  UserRound,
  Disc3,
  Feather,
} from "lucide-react";

import { api } from "./api";
import HeroPage from "./pages/HeroPage";
import DashboardPage from "./pages/DashboardPage";
import UploadPage from "./pages/UploadPage";
import AnalyzePage from "./pages/AnalyzePage";
import MixPage from "./pages/MixPage";
import BeatGeneratorPage from "./pages/BeatGeneratorPage";
import ShazamPage from "./pages/ShazamPage";

// Tier 4 AI Features Pages
import VoiceToBeatPage from "./pages/VoiceToBeatPage";
import StyleTransferPage from "./pages/StyleTransferPage";
import LyricsPage from "./pages/LyricsPage";
import RemixPage from "./pages/RemixPage";

// Voice Studio
import MyVoicePage from "./pages/MyVoicePage";
import CoverStudioPage from "./pages/CoverStudioPage";
import SingMySongPage from "./pages/SingMySongPage";

const CORE_NAV = [
  { id: "dashboard", label: "Dashboard",   Icon: LayoutDashboard, desc: "Studio Control Center" },
  { id: "upload",    label: "Uploads",     Icon: UploadCloud,     desc: "Audio track library" },
  { id: "analyze",   label: "AI Analysis",  Icon: BarChart2,       desc: "BPM, keys & structures" },
  { id: "mix",       label: "Mix Engine",   Icon: Sliders,         desc: "Auto-mix and transitions" },
  { id: "generate",  label: "Beat Gen",     Icon: Wand2,           desc: "Prompt-to-beat generator" },
  { id: "shazam",    label: "Shazam AI",    Icon: Mic,             desc: "Real-time recognition" },
];

const TIER4_NAV = [
  { id: "voice-to-beat",  label: "Voice-To-Beat", Icon: Mic,           desc: "Vocal sketch to track" },
  { id: "style-transfer", label: "Style Transfer", Icon: Flame,         desc: "Signature producer style" },
  { id: "lyrics",         label: "AI Lyrics",     Icon: MessageSquare,   desc: "Rhythm-aligned verses" },
  { id: "remix",          label: "Remix Engine",  Icon: RefreshCw,       desc: "Deconstruct & rebuild" },
];

const VOICE_NAV = [
  { id: "my-voice",     label: "My Voice",     Icon: UserRound, desc: "Clone your singing voice" },
  { id: "cover-studio", label: "Cover Studio", Icon: Disc3,     desc: "Any song, in your voice" },
  { id: "sing-my-song", label: "Sing My Song", Icon: Feather,   desc: "A new song, sung by you" },
];

export default function App() {
  const [page, setPage] = useState("hero");
  const [tracks, setTracks] = useState([]);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // Restore this browser's library from the API (uploads persist server-side).
  useEffect(() => {
    let cancelled = false;
    api.listFiles()
      .then((files) => {
        if (cancelled) return;
        setTracks((prev) => {
          const known = new Set(prev.map((t) => t.file_id));
          const restored = files
            .filter((f) => !known.has(f.file_id))
            .map((f) => ({ ...f, analyzed: false, uploadedAt: f.created_at }));
          return [...prev, ...restored];
        });
      })
      .catch(() => {}); // API offline: keep the in-memory library
    return () => { cancelled = true; };
  }, []);

  // If we are on the landing hero page, render it full screen without sidebar
  if (page === "hero") {
    return <HeroPage onEnter={(targetPage = "dashboard") => setPage(targetPage)} />;
  }

  return (
    <div className="app animate-in">
      {/* Mobile menu toggle */}
      <button
        className="btn btn-icon btn-ghost"
        onClick={() => setSidebarOpen(!sidebarOpen)}
        style={{
          position: "fixed",
          top: 16,
          left: 16,
          zIndex: 400,
          display: "none",
        }}
        aria-label="Toggle menu"
      >
        {sidebarOpen ? <X size={20} /> : <Menu size={20} />}
      </button>

      {/* Sidebar navigation */}
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        {/* Logo */}
        <div className="sidebar-logo">
          <div className="logo-icon">
            <Headphones size={24} color="white" strokeWidth={2.5} />
          </div>
          <div>
            <h1 className="gradient-text">AutoMixAI</h1>
            <p style={{
              fontSize: "0.65rem",
              color: "var(--text-dim)",
              letterSpacing: "0.08em",
              textTransform: "uppercase",
              marginTop: 2,
            }}>
              AI Music Platform
            </p>
          </div>
        </div>

        {/* Navigation Core */}
        <nav className="sidebar-nav">
          <p className="nav-section-label">Dashboard</p>
          <button
            className={`nav-item ${page === "dashboard" ? "active" : ""}`}
            onClick={() => {
              setPage("dashboard");
              setSidebarOpen(false);
            }}
          >
            <LayoutDashboard size={16} strokeWidth={page === "dashboard" ? 2.5 : 2} />
            <div style={{ flex: 1, textAlign: "left" }}>
              <span style={{ display: "block" }}>Studio Dashboard</span>
              <span style={{
                fontSize: "0.68rem",
                color: "var(--text-dim)",
                display: page === "dashboard" ? "block" : "none",
              }}>
                Control Center
              </span>
            </div>
          </button>

          <div className="nav-separator" />

          <p className="nav-section-label">Features</p>
          {CORE_NAV.filter(item => item.id !== "dashboard").map(({ id, label, Icon, desc }) => (
            <button
              key={id}
              className={`nav-item ${page === id ? "active" : ""}`}
              onClick={() => {
                setPage(id);
                setSidebarOpen(false);
              }}
            >
              <Icon size={16} strokeWidth={page === id ? 2.5 : 2} />
              <div style={{ flex: 1, textAlign: "left" }}>
                <span style={{ display: "block" }}>{label}</span>
                <span style={{
                  fontSize: "0.68rem",
                  color: "var(--text-dim)",
                  display: page === id ? "block" : "none",
                }}>
                  {desc}
                </span>
              </div>
              {id === "upload" && tracks.length > 0 && (
                <span className="nav-badge">{tracks.length}</span>
              )}
            </button>
          ))}

          <div className="nav-separator" />

          {/* Tier 4 Navigation */}
          <p className="nav-section-label">AI Lab</p>
          {TIER4_NAV.map(({ id, label, Icon, desc }) => (
            <button
              key={id}
              className={`nav-item ${page === id ? "active" : ""}`}
              onClick={() => {
                setPage(id);
                setSidebarOpen(false);
              }}
            >
              <Icon size={16} strokeWidth={page === id ? 2.5 : 2} color="var(--accent-primary)" />
              <div style={{ flex: 1, textAlign: "left" }}>
                <span style={{ display: "block" }}>{label}</span>
                <span style={{
                  fontSize: "0.68rem",
                  color: "var(--text-dim)",
                  display: page === id ? "block" : "none",
                }}>
                  {desc}
                </span>
              </div>
            </button>
          ))}

          <div className="nav-separator" />

          {/* Voice Studio Navigation */}
          <p className="nav-section-label">Voice Studio</p>
          {VOICE_NAV.map(({ id, label, Icon, desc }) => (
            <button
              key={id}
              className={`nav-item ${page === id ? "active" : ""}`}
              onClick={() => {
                setPage(id);
                setSidebarOpen(false);
              }}
            >
              <Icon size={16} strokeWidth={page === id ? 2.5 : 2} color="var(--accent-primary)" />
              <div style={{ flex: 1, textAlign: "left" }}>
                <span style={{ display: "block" }}>{label}</span>
                <span style={{
                  fontSize: "0.68rem",
                  color: "var(--text-dim)",
                  display: page === id ? "block" : "none",
                }}>
                  {desc}
                </span>
              </div>
            </button>
          ))}
        </nav>

        {/* Footer */}
        <div className="sidebar-footer">
          <button
            className="btn btn-ghost btn-sm"
            onClick={() => setPage("hero")}
            style={{
              width: "100%",
              justifyContent: "flex-start",
              padding: "8px 12px",
              color: "var(--text-muted)",
              marginBottom: 12,
              borderRadius: "var(--radius-md)"
            }}
          >
            <LogOut size={14} style={{ marginRight: 6 }} />
            Exit Studio
          </button>
          <div style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            marginBottom: 8,
          }}>
            <Sparkles size={12} color="var(--accent-primary)" />
            <span style={{ color: "var(--text-muted)", fontSize: "0.72rem" }}>
              Powered by AI
            </span>
          </div>
          <p>
            librosa · Web Audio API · FastAPI
          </p>
          <p style={{ marginTop: 4, opacity: 0.6 }}>
            v3.0 — Black/Red Edition
          </p>
        </div>
      </aside>

      {/* Main Content Render */}
      <main className="main-content">
        {page === "dashboard" && (
          <DashboardPage tracks={tracks} setPage={setPage} />
        )}
        {page === "upload" && (
          <UploadPage tracks={tracks} setTracks={setTracks} />
        )}
        {page === "analyze" && (
          <AnalyzePage tracks={tracks} setTracks={setTracks} />
        )}
        {page === "mix" && (
          <MixPage tracks={tracks} />
        )}
        {page === "generate" && (
          <BeatGeneratorPage />
        )}
        {page === "shazam" && (
          <ShazamPage />
        )}

        {/* Tier 4 Pages */}
        {page === "voice-to-beat" && (
          <VoiceToBeatPage />
        )}
        {page === "style-transfer" && (
          <StyleTransferPage tracks={tracks} />
        )}
        {page === "lyrics" && (
          <LyricsPage tracks={tracks} />
        )}
        {page === "remix" && (
          <RemixPage tracks={tracks} />
        )}

        {/* Voice Studio Pages */}
        {page === "my-voice" && <MyVoicePage />}
        {page === "cover-studio" && (
          <CoverStudioPage tracks={tracks} setTracks={setTracks} setPage={setPage} />
        )}
        {page === "sing-my-song" && <SingMySongPage setPage={setPage} />}
      </main>

      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0,0,0,0.5)",
            zIndex: 99,
            display: "none",
          }}
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <style>{`
        @media (max-width: 960px) {
          .app > button:first-child {
            display: flex !important;
          }
          .app > div:last-child {
            display: block !important;
          }
        }
      `}</style>
    </div>
  );
}
