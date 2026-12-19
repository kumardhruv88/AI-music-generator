"""Seed-VC singing voice conversion on a Modal GPU (see docs/adr/ADR-007).

Deploy:   modal secret create seedvc-auth SEEDVC_TOKEN=<long random string>
          modal deploy infra/modal/seed_vc_app.py
Then set SEEDVC_URL (printed by deploy) and SEEDVC_TOKEN on the backend.

HTTP contract (backend client: backend/src/automix/voice/conversion.py):
  POST /convert      {source_b64, reference_b64, settings} -> 202 {call_id}
  GET  /result/{id}  -> 202 {status: "pending"} | 200 {audio_b64, sample_rate, similarity, model}
  GET  /health       -> 200 {ok: true}

Seed-VC is GPL-3.0 and runs here as a separate service, called over HTTP only.
"""

from __future__ import annotations

import base64
import glob
import hmac
import os
import subprocess
import tempfile

import modal

SEED_VC_DIR = "/opt/seed-vc"
SEED_VC_REPO = "https://github.com/Plachtaa/seed-vc"
SEED_VC_COMMIT = "main"  # the repo is archived (Nov 2025), so main is frozen
MODEL_NAME = "seed-vc-svc-44k"
MAX_SOURCE_S = 330  # full songs up to 5.5 min
MAX_REFERENCE_S = 30
WEIGHTS_DIR = "/weights"  # Seed-VC uses at most ~30 s of reference

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "build-essential")
    .run_commands(
        f"git clone {SEED_VC_REPO} {SEED_VC_DIR}",
        f"cd {SEED_VC_DIR} && git checkout {SEED_VC_COMMIT}",
        f"pip install -r {SEED_VC_DIR}/requirements.txt",
        # Seed-VC downloads checkpoints into ./checkpoints: point it at the volume.
        f"rm -rf {SEED_VC_DIR}/checkpoints && ln -s {WEIGHTS_DIR}/checkpoints "
        f"{SEED_VC_DIR}/checkpoints",
    )
    .pip_install("resemblyzer==0.1.4", "soundfile", "fastapi[standard]")
    .env({"HF_HOME": f"{WEIGHTS_DIR}/hf"})
)

# Model weights download on first run and stay on the volume, so cold starts skip them.
weights = modal.Volume.from_name("seedvc-weights", create_if_missing=True)
app = modal.App("seed-vc", image=image)
auth = modal.Secret.from_name("seedvc-auth")


def build_command(source: str, reference: str, out_dir: str, s: dict) -> list[str]:
    """Seed-VC CLI args; every value is validated/coerced so nothing user-supplied reaches the
    shell as raw text (we also never use shell=True)."""
    steps = min(100, max(4, int(s.get("diffusion_steps", 30))))
    cfg = min(1.0, max(0.0, float(s.get("cfg_rate", 0.7))))
    shift = min(24, max(-24, int(s.get("semitone_shift", 0))))
    length = min(2.0, max(0.5, float(s.get("length_adjust", 1.0))))
    return [
        "python", "inference.py",
        "--source", source, "--target", reference, "--output", out_dir,
        "--diffusion-steps", str(steps), "--length-adjust", str(length),
        "--inference-cfg-rate", str(cfg),
        "--f0-condition", str(bool(s.get("f0_condition", True))),
        "--auto-f0-adjust", str(bool(s.get("auto_f0_adjust", False))),
        "--semi-tone-shift", str(shift),
        "--fp16", "True",
    ]


@app.cls(gpu="L4", timeout=900, scaledown_window=240, max_containers=2,
         volumes={WEIGHTS_DIR: weights})
class SeedVC:
    @modal.enter()
    def load(self) -> None:
        from resemblyzer import VoiceEncoder

        os.makedirs(f"{WEIGHTS_DIR}/checkpoints", exist_ok=True)
        self.encoder = VoiceEncoder("cuda")

    def _similarity(self, a: str, b: str) -> float:
        import numpy as np
        from resemblyzer import preprocess_wav

        ea = self.encoder.embed_utterance(preprocess_wav(a))
        eb = self.encoder.embed_utterance(preprocess_wav(b))
        return float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb)))

    @modal.method()
    def convert(self, source: bytes, reference: bytes, settings: dict) -> dict:
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            src, ref, out_dir = (os.path.join(tmp, n) for n in ("source", "reference", "out"))
            os.makedirs(out_dir)
            # ffmpeg normalises any input format (mp3/flac/wav) and enforces the length caps.
            for data, path, cap in ((source, src, MAX_SOURCE_S), (reference, ref,
                                                                    MAX_REFERENCE_S)):
                with open(path + ".in", "wb") as f:
                    f.write(data)
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path + ".in", "-t",
                                str(cap), "-ac", "1", "-ar", "44100", path + ".wav"],
                               check=True, timeout=120)
            subprocess.run(build_command(src + ".wav", ref + ".wav", out_dir, settings),
                           cwd=SEED_VC_DIR, check=True, timeout=840)
            weights.commit()  # persist any newly downloaded checkpoints
            outputs = sorted(glob.glob(os.path.join(out_dir, "*.wav")))
            if not outputs:
                raise RuntimeError("Seed-VC produced no output")
            result = outputs[-1]
            info = sf.info(result)
            with open(result, "rb") as f:
                audio = f.read()
            similarity = self._similarity(result, ref + ".wav")
        return {"audio_b64": base64.b64encode(audio).decode(), "sample_rate": info.samplerate,
                "similarity": round(similarity, 4), "model": MODEL_NAME}


@app.function(secrets=[auth], timeout=120)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    api = FastAPI(title="seed-vc", docs_url=None, redoc_url=None)
    token = os.environ["SEEDVC_TOKEN"]

    def check(authorization: str | None) -> None:
        scheme, _, given = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(given, token):
            raise HTTPException(401, "bad token")

    class ConvertIn(BaseModel):
        source_b64: str = Field(max_length=80_000_000)
        reference_b64: str = Field(max_length=10_000_000)
        settings: dict = Field(default_factory=dict)

    @api.get("/health")
    def health():
        return {"ok": True}

    @api.post("/convert", status_code=202)
    def convert(body: ConvertIn, authorization: str | None = Header(None)):
        check(authorization)
        try:
            source = base64.b64decode(body.source_b64, validate=True)
            reference = base64.b64decode(body.reference_b64, validate=True)
        except ValueError as exc:
            raise HTTPException(400, "invalid base64") from exc
        call = SeedVC().convert.spawn(source, reference, body.settings)
        return {"call_id": call.object_id}

    @api.get("/result/{call_id}")
    def result(call_id: str, authorization: str | None = Header(None)):
        check(authorization)
        try:
            call = modal.FunctionCall.from_id(call_id)
            output = call.get(timeout=0)
        except TimeoutError:
            return JSONResponse({"status": "pending"}, status_code=202)
        except modal.exception.OutputExpiredError as exc:
            raise HTTPException(410, "result expired") from exc
        except Exception as exc:  # the conversion itself failed
            raise HTTPException(500, f"conversion failed: {type(exc).__name__}") from exc
        return output

    return api
