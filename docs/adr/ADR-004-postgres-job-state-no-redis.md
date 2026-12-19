# ADR-004: Postgres holds job state; no Redis or Celery

- **Status:** Accepted (2026-12-19)
- **Context:** Long-running jobs need status, progress and results. Classic stacks add Redis plus Celery or RQ workers, which means another service to host and pay for.
- **Decision:** A `jobs` table in Postgres is the source of truth. The API spawns Modal functions, and workers write progress and results directly to Postgres. The frontend polls `GET /v1/jobs/{id}`. A cron reaper fails stuck jobs.
- **Consequences:** One fewer moving part, and it is free. Polling adds about 1.5 s of latency in the worst case. Revisit with SSE or a queue if throughput exceeds about 20 jobs/s or if we leave Modal.
