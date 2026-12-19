# ADR-006: Cloudflare R2 for audio files

- **Status:** Accepted (2026-12-19)
- **Context:** Audio files are large and downloaded repeatedly (players, downloads). Egress fees dominate the cost on S3 or GCS. Supabase's free tier caps uploads at 50 MB and total storage at 1 GB.
- **Decision:** Store uploads and outputs in Cloudflare R2 (10 GB free, zero egress), accessed through the S3 API with presigned URLs, and use MinIO locally. Lifecycle rules delete anonymous files after 7 days.
- **Consequences:** S3 compatibility keeps us portable. Presigned URLs mean the API never streams audio itself, which keeps it light.
