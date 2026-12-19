# AutoMix trained heads

## Genre (FMA, commercial-licence tracks)

Train / val / test clips: 2194 / 340 / 259; 8 classes. Chosen: hidden=256, weight decay=0.0001.

| | Accuracy | Macro F1 |
|---|---|---|
| Trained head (all test clips) | 0.683 | 0.471 |
| Trained head (218 clips with an AudioSet equivalent) | 0.771 | 0.568 |
| Previous AudioSet mapping (same clips) | 0.839 | 0.596 |

## Instruments (OpenMIC-2018)

Train / val / test clips: 12678 / 2237 / 5085. Chosen: hidden=256, weight decay=0.05.

| | mAP | Macro F1 |
|---|---|---|
| Trained head | 0.861 | 0.800 |
| Previous AudioSet mapping | 0.835 | 0.733 |

| Instrument | AP | F1 | Baseline AP |
|---|---|---|---|
| accordion | 0.756 | 0.656 | 0.742 |
| banjo | 0.782 | 0.688 | 0.750 |
| bass | 0.805 | 0.675 | 0.516 |
| cello | 0.904 | 0.839 | 0.888 |
| clarinet | 0.562 | 0.539 | 0.536 |
| cymbals | 0.987 | 0.959 | 0.976 |
| drums | 0.985 | 0.943 | 0.978 |
| flute | 0.747 | 0.600 | 0.711 |
| guitar | 0.997 | 0.979 | 0.994 |
| mallet_percussion | 0.915 | 0.827 | 0.893 |
| mandolin | 0.669 | 0.661 | 0.713 |
| organ | 0.695 | 0.680 | 0.679 |
| piano | 0.995 | 0.965 | 0.989 |
| saxophone | 0.945 | 0.859 | 0.925 |
| synthesizer | 0.976 | 0.972 | 0.976 |
| trombone | 0.834 | 0.779 | 0.818 |
| trumpet | 0.897 | 0.801 | 0.851 |
| ukulele | 0.801 | 0.701 | 0.805 |
| violin | 0.976 | 0.918 | 0.976 |
| voice | 0.992 | 0.958 | 0.985 |
