# Audio tagger models

Built by `.github/workflows/export-tagger.yml` (script: `infra/models/export_efficientat.py`);
do not edit by hand. To rebuild, change the script or run the workflow.

| File | What it is |
| --- | --- |
| `efficientat_mn10_as.onnx` | EfficientAT MobileNetV3 (width 1.0), AudioSet, 527 sigmoid outputs. Default. |
| `efficientat_mn04_as.onnx` | Same, width 0.4: about 5x smaller, slightly less accurate (`AUTOMIX_TAGGER_MODEL=mn04_as`). |
| `efficientat_mel_basis.npy` | 128 x 513 Kaldi mel filterbank used by the numpy front end. |
| `efficientat_reference.npz` | Test waveform with torch's mel and probabilities (parity tests). |
| `audioset_labels.csv` | AudioSet class names. |

Input `mel` is `[1, 1, 128, frames]` from `automix.analysis.tagger.log_mel` (32 kHz mono);
output `probs` is `[1, 527]`.

## Licences

- EfficientAT code: MIT, https://github.com/fschmid56/EfficientAT
- The pretrained weights come from the project's v0.0.1 release, which states no separate
  licence. They were trained on AudioSet, whose labels are CC BY 4.0 and whose audio comes from
  YouTube. Before any commercial launch, confirm the weight licence with the author or replace
  these with heads trained on commercially licensed data (see the model roadmap).
- AudioSet ontology / class names: CC BY-SA 4.0, Google.
