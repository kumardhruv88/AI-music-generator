# ADR-005: Hybrid song recognition (own fingerprint index + AudD fallback)

- **Status:** Accepted (2026-12-19)
- **Context:** The previous recognizer used Dejavu on a database built by scraping YouTube with yt-dlp, on a third party's Space. Scraping is a ToS and copyright risk. AcoustID is non-commercial. Recognising mainstream songs needs a licensed global catalogue.
- **Decision:** Re-implement the constellation-hash algorithm (Dejavu/Wang) on Postgres for content we have rights to (own, partner, CC-BY and generated tracks), and fall back to the AudD API for the global catalogue, with caching and a budget guard. No scraping.
- **Consequences:** Small running cost for AudD (from $5/mo). Coverage of mainstream music depends on AudD. Our own index grows with generated content and partners.
