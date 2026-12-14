# Joint embeddings on real ORION measurements

`multimodal joint-embedding` was run on 17 November 2026 on 40 sections from 39 participants
of the [ORION colorectal dataset](https://www.tissue-atlas.org/atlas-datasets/lin-chen-campton-2023/)
([paper](https://doi.org/10.1038/s43018-023-00576-1)). The workflow ran end to end, but the
shared representation did not beat concatenating the original features.

## Design

| Item | Value |
|---|---|
| Observations | 64 cells per section (seed 20261117), 2560 pairs; H&E and ORION nuclei matched one-to-one within 5 µm |
| First view | 11 features: five log1p nuclear measurements, five PanNuke class indicators, classification probability |
| Second view | 5 features: log1p count of each PanNuke class within 50 µm, no edge correction |
| Outcome | Participant mean of log1p raw Ki67 fluorescence |
| Folds | Five outer and three inner participant folds; ridge penalties `0.01, 0.1, 1, 10, 100` |
| Dimension | 1. The planned 3 failed the rank guard, as did 2; it was changed before any held-out score was seen |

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

## Limits

- Exploratory: the dimension was amended after the planned design failed.
- One cohort, one outcome (a sampled assay summary, not a clinical endpoint), no intervals.
- The prepared ORION features are not in this repository. Their upstream segmentation,
  classification and registration were used as prepared, not validated.
