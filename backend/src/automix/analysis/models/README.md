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
outputs are `probs` `[1, 527]` and `embedding` `[1, 960]` (mn10) / `[1, 384]` (mn04), the
pooled features our trained heads read.

## Trained heads (ours)

Trained on Kaggle by `infra/kaggle/` (kernel 1 extracts features, kernel 2 trains); run in
numpy by `automix.analysis.heads`. Input is the embedding concatenated with
`log(probs + 1e-4)`, standardised with the stored mean / std.

| File | What it is |
| --- | --- |
| `genre_head.npz` | *Not shipped.* FMA top-level genre, softmax. The first run (2,194 training tracks) scored 0.771 accuracy against AudioSet's 0.839 on the same test clips (Folk and Pop F1 0), so genre stays with AudioSet. When present it overrides AudioSet's genre unless AudioSet's pick is a finer subgenre (rock -> metal). |
| `instrument_head.npz` | OpenMIC-2018's 20 instruments incl. voice, sigmoid with per-class thresholds. Sets instruments and `has_vocals`. Test mAP 0.861 / macro F1 0.800 vs AudioSet mapping 0.835 / 0.733 (5,085 clips). |
| `heads_metrics.json`, `heads_report.md` | Test-split scores next to the zero-shot AudioSet mapping they replace. |

Heads only load for the tagger model they were trained on (`tagger` field, mn10_as).

## Licences

- EfficientAT code: MIT, https://github.com/fschmid56/EfficientAT
- The pretrained weights come from the project's v0.0.1 release, which states no separate
  licence. They were trained on AudioSet, whose labels are CC BY 4.0 and whose audio comes from
  YouTube. Before any commercial launch, confirm the weight licence with the author or replace
  these with heads trained on commercially licensed data (see the model roadmap).
- AudioSet ontology / class names: CC BY-SA 4.0, Google.
- Genre head training data: Free Music Archive (Defferrard et al., "FMA: A Dataset for Music
  Analysis", ISMIR 2017), restricted to tracks under licences that allow commercial use
  (CC BY, CC BY-SA, CC BY-ND, CC0, public domain). Non-commercial tracks and recordings marked
  only "common law protection" were excluded. No audio is shipped, only learned weights.
- Instrument head training data: OpenMIC-2018 (Humphrey, Durand, McFee, ISMIR 2018),
  CC BY 4.0.
