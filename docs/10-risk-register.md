# 10 — Risk Register

Likelihood (L) and impact (I) are rated 1–5. Score = L × I. Review this register at every phase gate.

| # | Risk | L | I | Score | Mitigation | Owner |
|---|---|---|---|---|---|---|
| R1 | **ACE-Step weights licence** turns out to be unclear or restrictive | 2 | 5 | 10 | Get written confirmation (L1). The provider interface lets us switch to HeartMuLa (Apache-2.0) or fal-hosted models within a few days. | Founder |
| R2 | Recognition catalogue built from copyrighted audio without rights | 3 | 5 | **15** | No scraping. Index only owned, partner and CC-BY material; use AudD for mainstream songs; legal sign-off (L3). | Founder |
| R3 | Generated music resembles copyrighted works, or users request artist impersonation | 3 | 4 | 12 | Artist-name prompt filter, generic style names (L4), ToS with user warranties, metadata tagging, takedown process | Founder + Eng |
| R4 | Free tiers change or disappear (as happened with HF and MiniMax) | 4 | 3 | 12 | Provider-agnostic adapters; infrastructure as code; cost model reviewed each phase; Modal startup credits | Eng |
| R5 | GPU cold starts make generation feel slow | 4 | 3 | 12 | Modal memory snapshots, `min_containers=1` at peak times, progress UI, short-duration presets | Eng |
| R6 | Analysis accuracy is lower than users expect (genre is subjective) | 3 | 3 | 9 | Show confidence and top-3; evaluation set; allow user correction (feedback data for future fine-tuning) | Eng |
| R7 | Merging before the backend is live breaks the production Vercel site | 3 | 4 | 12 | Merge order in [06 §2a](06-infrastructure-and-hosting.md); Vercel preview QA; branch protection | Eng |
| R8 | Long jobs time out on the free Render instance or in the browser | 3 | 3 | 9 | Async job API with polling; heavy work is never inside the request | Eng |
| R9 | Abuse: free GPU minutes drained by bots | 3 | 4 | 12 | Rate limits, quotas, CAPTCHA (Cloudflare Turnstile, free) on generation, auth in Phase 4 | Eng |
| R10 | Single-developer bus factor | 4 | 4 | **16** | These docs, ADRs, small PRs, runbooks, all credentials in a shared vault | Founder |
| R11 | GPL (Rubber Band / pedalboard) becomes a problem if we ever ship on-device or desktop software | 2 | 3 | 6 | Server-side only; keep the MIT/ISC fallback behind a flag (L2) | Eng |
| R12 | AudD costs grow with popularity | 3 | 2 | 6 | Cache by fingerprint, per-user caps, grow our own catalogue, negotiate a startup plan | Founder |
| R13 | User uploads contain copyrighted songs that we process and re-distribute (remix, style transfer) | 4 | 4 | **16** | Outputs are private to the uploader by default; no public sharing of remixes of uploaded material without a rights attestation; DMCA process | Founder |
