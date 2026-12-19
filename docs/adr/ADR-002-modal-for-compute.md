# ADR-002: Run heavy compute on Modal; keep the API thin

- **Status:** Accepted (2026-12-19)
- **Context:** Hugging Face Spaces now requires PRO for new Docker/Gradio Spaces, and ZeroGPU quotas are tiny. Free API hosts (Render, Railway) give 512 MB RAM, too little for torch models. GPU generation needs scale-to-zero to stay inside a startup budget.
- **Options:** HF Spaces PRO ($9/mo plus a GPU upgrade); RunPod Serverless (no recurring free credit); Replicate/fal (per-call, no custom code); **Modal** ($30/mo free credit, per-second billing, Python-native, CPU and GPU).
- **Decision:** All analysis, mixing, stems and generation run as Modal functions. The FastAPI service holds no ML dependencies. An `Executor` interface (`local` | `modal`) keeps the code portable.
- **Consequences:** Cold starts must be managed (snapshots, warm containers at peak). There is vendor coupling at the executor layer only; swapping to RunPod or self-hosted GPUs means one new executor implementation.
