# 11 — Design System (frontend)

The UI already exists and looks good, so this document **records** the system that is in `frontend/src/index.css` ("Futuristic Design System v3.0 — Jet Black / Crimson Red / Pure White") and sets rules for every *new* screen or component we add. Don't redesign. Extend consistently.

## 1. Tokens (source of truth: `:root` in `frontend/src/index.css`)

### Colour
| Token | Value | Use |
|---|---|---|
| `--bg-primary` / `--bg-secondary` / `--bg-tertiary` | `#000000` / `#060606` / `#0a0a0a` | App background layers |
| `--bg-card` / `--bg-card-hover` / `--bg-elevated` | `#0d0d0d` / `#141414` / `#1a1a1a` | Cards, hover, popovers |
| `--bg-glass` | `rgba(10,10,10,.88)` | Sidebar, overlays (`.glass`) |
| `--accent-primary` | `#E53935` (crimson) | Primary actions, active nav, highlights |
| `--accent-secondary` / `--accent-tertiary` | `#EF5350` / `#E57373` | Hover, secondary emphasis |
| `--accent-gradient` | `135deg #C62828 → #E53935` | Primary buttons, hero accents |
| `--text-primary` / `--text-secondary` / `--text-muted` / `--text-dim` | `#fff` / `#c0c0c0` / `#888` / `#555` | Text hierarchy |
| `--border-color` / `--border-color-light` | white 8% / 15% | Hairlines |
| `--success` / `--warning` / `--error` / `--info` | `#00E676` / `#FFB300` / `#FF1744` / `#2979FF` | Status (with matching `*-glow` tints) |

### Typography
- `--font-sans` / `--font-display`: **Inter**. `--font-mono`: **JetBrains Mono**, used for numbers such as BPM, durations, IDs and key (`.mono`).
- Base size 14 px, line-height 1.5, letter-spacing -0.01em.
- `index.html` also loads **Space Grotesk**, but no token uses it. Either adopt it as `--font-display` for headings or remove the font request (about 30 KB saved). Decision: remove it unless brand guidelines say otherwise.

### Spacing, radius, elevation, motion
- Spacing on a 4 px grid: `--space-1` (4) … `--space-12` (48).
- Radius: `xs 4 · sm 6 · md 8 · lg 12 · xl 16 · 2xl 24 · full`.
- Shadows `--shadow-sm…xl`, plus crimson `--shadow-glow(-strong)` for focus and active states.
- Motion: `--transition-fast` 0.1 s, `normal` 0.18 s, `slow` 0.3 s, `bounce` 0.35 s. Animations: `fadeIn`, `fadeInScale`, `pulse`, `glow`, `spin`.
- Z-index scale: `base 0 · above 10 · modal 100 · tooltip 200 · overlay 300 · hero 500`.

## 2. Component inventory (CSS classes)
| Component | Classes | Notes |
|---|---|---|
| Layout | `.app`, `.sidebar`, `.main-content`, `.page-header` | Sidebar navigation with sections Dashboard / Features / AI Lab |
| Navigation | `.nav-item`, `.nav-badge`, `.nav-section-label`, `.nav-separator` | |
| Surfaces | `.card`, `.feature-card`, `.stat-card`, `.glass`, `.glow-border` | |
| Buttons | `.btn` + `.btn-primary` / `-secondary` / `-ghost`, sizes `-sm` / `-lg`, `.btn-icon` | |
| Forms | `.input`, `.textarea`, `.crossfade-slider` | Native `<select>` and range inputs are styled inline in pages |
| Feedback | `.status-success` / `-loading` / `-error` / `-info`, `.spinner(-lg)`, `.empty-state` | |
| Data | `.tag(-sm)`, `.track-list`, `.track-item`, `.analysis-grid`, `.mix-layout`, `.mix-deck` | |
| Audio | WaveSurfer instances, `.audio-player` | |
| Landing | `.hero-*`, `.landing-*` (Three.js depth-map hero) | |

## 3. Observations and improvement backlog (frontend tech debt)
| # | Issue | Proposal | Priority |
|---|---|---|---|
| D1 | About **420 inline `style={{…}}` objects** across the pages, many repeating colours and spacing | Extract repeated patterns into classes (`.field`, `.select`, `.slider`, `.result-card`, `.player`); follow up page by page, never in feature PRs | P2 |
| D2 | No shared components folder; WaveSurfer and player code is duplicated (Analyze, Mix, BeatGen) | Create `src/components/` with `<WaveformPlayer url>`, `<JobProgress job>`, `<TrackSelect tracks>`, `<ErrorBanner>`, `<DownloadButton>` | P1 (needed for the Phase 3 page wiring) |
| D3 | **Contrast:** `--text-dim #555` on black ≈ 2.8:1 and `--accent-primary #E53935` on black ≈ 4.1:1 fail WCAG AA for body text (4.5:1) | Use `--text-dim` only for decoration; use `--accent-secondary #EF5350` (≈ 4.8:1) for small crimson text | P1 |
| D4 | Mobile menu toggle has `display: none` inline, so the sidebar can't open on small screens | Show the toggle below 960 px through CSS | P1 |
| D5 | No routing: page state lives in `useState`, so refresh returns to the hero and links can't be shared | Add hash-based routing (`#/mix`) with no new dependency, or react-router (MIT) | P2 |
| D6 | No real progress for long jobs | `<JobProgress>` showing the stages from `job.stage` and `job.progress` | P1 |
| D7 | Bundle over 500 kB (three.js hero in the main chunk; Vite warns) | Lazy-load `HeroPage` and the Three.js scene with `React.lazy` | P2 |
| D8 | Focus states and ARIA labels are missing on several icon buttons | Add `:focus-visible` ring (`--shadow-glow-strong`) and `aria-label`s | P1 |

## 4. Rules for new UI
1. Use tokens only. No new hex values in JSX.
2. Every async action has four states: idle, running (with `<JobProgress>`), success, error (`.status-error` with the API's `detail`).
3. Every generated or processed audio result offers **play, waveform, download** and, where relevant, **A/B against the original**.
4. Numbers (BPM, key, LUFS, durations) use `.mono`.
5. Icons come from `lucide-react` only, at 16 / 20 / 24 px.
6. New features live in the existing navigation sections. AI Lab is for experimental features.
7. Respect `prefers-reduced-motion`: disable `glow` and `pulse` animations.
