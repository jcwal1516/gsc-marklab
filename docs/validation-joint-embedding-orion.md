# ORION joint embeddings

[Colorectal dataset](https://www.tissue-atlas.org/atlas-datasets/lin-chen-campton-2023/)
([paper](https://doi.org/10.1038/s43018-023-00576-1)). 17 November 2026,
40 sections, 39 participants.

## Design

- 64 cells/section, seed 20261117. 2,560 one-to-one H&E/ORION pairs within 5 µm.
- Five log1p nuclear measures, five PanNuke indicators and class probability
  vs five log1p PanNuke counts within 50 µm (no edge correction).
- Mean log1p raw Ki67 over 10,000 source nuclei/section (seed 20261021,
  no target stratification). Equal section weights per participant.
- Five outer, three inner participant folds. Ridge penalties 0.01, 0.1, 1, 10, 100.
  Planned dimension 3 and fallback 2 failed rank checks. Switched to 1 before scoring.

## Results

Held-out error over the 39 participants, in log1p fluorescence units.

| Predictor | RMSE | MAE |
|---|---:|---:|
| Nuclear measurements | 0.154638 | 0.102542 |
| Spatial neighborhood counts | 0.152511 | 0.102283 |
| Concatenated original features | 0.151584 | 0.101561 |
| Shared representation | 0.153255 | 0.107048 |
| Original plus shared features | 0.151040 | 0.101135 |
| Linear kernel fusion | 0.153336 | 0.100240 |
| Training-target mean | 0.164401 | 0.111060 |

A model saved by `fit` on outer fold zero and applied by `transform` to 512 held-out cells
matched a direct calculation within 4.5e-16 (limit 1e-12).

## Reproduce

```sh
python examples/public-cohorts/prepare_joint_embedding_orion.py \
  --root /path/to/crc-he-information-20261021 \
  --identity /path/to/cohort_identity.json --dimensions 1 > input.json
marklab multimodal joint-embedding evaluate --input input.json --out evaluation.json
```

Exploratory single-cohort assay summary, no clinical endpoint or intervals.
Prepared features are external to this repository. Upstream segmentation, classification and registration unvalidated.
