"""Export EfficientAT AudioSet taggers to ONNX (runs in GitHub Actions; needs torch).

Outputs, for each model, into OUT_DIR:
  efficientat_<name>.onnx     input "mel" [1, 1, 128, frames] -> "probs" [1, 527] (sigmoid) and
                              "embedding" [1, D] (the pooled features the AudioSet head reads;
                              D = 960 for mn10, 384 for mn04), used by our own trained heads
  efficientat_mel_basis.npy   [128, 513] Kaldi mel filterbank used by the preprocessing
  efficientat_reference.npz   a fixed test waveform with torch's mel and probabilities, so the
                              backend's numpy preprocessing and the ONNX model can be verified
  audioset_labels.csv         the 527 AudioSet class names (CC BY-SA 4.0 ontology)

Model code: https://github.com/fschmid56/EfficientAT (MIT). Weights from its v0.0.1 release.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio

REPO = Path(sys.argv[1])  # EfficientAT checkout
OUT = Path(sys.argv[2])
MODELS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["mn04_as", "mn10_as"]
sys.path.insert(0, str(REPO))

from helpers.utils import NAME_TO_WIDTH  # noqa: E402
from models.mn.model import get_model  # noqa: E402
from models.preprocess import AugmentMelSTFT  # noqa: E402

SR, N_MELS, WIN, HOP, N_FFT = 32000, 128, 800, 320, 1024


class Tagger(torch.nn.Module):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, features = self.net(mel)
        return torch.sigmoid(logits), features.reshape(mel.shape[0], -1)


def reference_wave() -> np.ndarray:
    """8 s: a chord, a drum-like noise burst pattern and a sweep (deterministic)."""
    rng = np.random.default_rng(1234)
    t = np.arange(SR * 8) / SR
    chord = sum(0.15 * np.sin(2 * np.pi * f * t) for f in (220.0, 277.2, 329.6))
    hits = np.zeros_like(t)
    for start in np.arange(0, 8, 0.5):
        i = int(start * SR)
        hits[i:i + 1600] += rng.standard_normal(1600) * np.exp(-np.arange(1600) / 300) * 0.4
    sweep = 0.1 * np.sin(2 * np.pi * (200 + 300 * t) * t)
    return (chord + hits + sweep).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mel = AugmentMelSTFT(n_mels=N_MELS, sr=SR, win_length=WIN, hopsize=HOP, n_fft=N_FFT)
    mel.eval()
    basis, _ = torchaudio.compliance.kaldi.get_mel_banks(
        N_MELS, N_FFT, SR, mel.fmin, mel.fmax, vtln_low=100.0, vtln_high=-500.0,
        vtln_warp_factor=1.0)
    basis = torch.nn.functional.pad(basis, (0, 1), mode="constant", value=0)
    np.save(OUT / "efficientat_mel_basis.npy", basis.numpy().astype(np.float32))

    wave = reference_wave()
    with torch.no_grad():
        spec = mel(torch.from_numpy(wave)[None, :])  # [1, 128, frames]
    ref = {"wave": wave, "mel": spec.numpy()[0], "fmax": np.array(mel.fmax)}

    for name in MODELS:
        net = get_model(width_mult=NAME_TO_WIDTH(name), pretrained_name=name,
                        strides=[2, 2, 2, 2], head_type="mlp")
        model = Tagger(net).eval()
        x = spec.unsqueeze(0)  # [1, 1, 128, frames]
        with torch.no_grad():
            probs_t, emb_t = model(x)
        probs, emb = probs_t.numpy()[0], emb_t.numpy()[0]
        path = OUT / f"efficientat_{name}.onnx"
        torch.onnx.export(model, (x,), str(path), input_names=["mel"],
                          output_names=["probs", "embedding"], dynamic_axes={"mel": {3: "frames"}}, opset_version=17,
                          do_constant_folding=True)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        onnx_probs, onnx_emb = (o[0] for o in sess.run(None, {"mel": x.numpy()}))
        diff = float(np.abs(onnx_probs - probs).max())
        emb_diff = float(np.abs(onnx_emb - emb).max() / (np.abs(emb).max() + 1e-9))
        print(f"{name}: {path.stat().st_size / 1e6:.2f} MB, embedding dim {emb.shape[0]}, "
              f"max |onnx - torch| = {diff:.2e} (embedding rel. {emb_diff:.2e})")
        assert diff < 1e-3 and emb_diff < 1e-3, "ONNX export does not match torch"
        ref[f"probs_{name}"] = probs
        ref[f"embedding_{name}"] = emb
        top = np.argsort(probs)[::-1][:5]
        print("   top5:", top.tolist())

    np.savez_compressed(OUT / "efficientat_reference.npz", **ref)
    shutil.copy(REPO / "metadata" / "class_labels_indices.csv", OUT / "audioset_labels.csv")


if __name__ == "__main__":
    main()
