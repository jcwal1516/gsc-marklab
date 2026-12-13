# Joint embeddings on real ORION measurements

This is an executed real-data check of `multimodal joint-embedding`, performed on
17 November 2026. It establishes execution on paired spatial measurements and reusable
model application. It does **not** establish improved predictive performance, independent
clinical validation, or a promotion beyond the Research evidence tier.

## Source and design

The source is the existing ORION CRC H&E/IF preparation on Studio, derived from the
[Lin, Chen, Campton et al. ORION dataset](https://www.tissue-atlas.org/atlas-datasets/lin-chen-campton-2023/).
The source study acquired multiplex IF and H&E on the same sections; see the
[original paper](https://doi.org/10.1038/s43018-023-00576-1).

The curated input lives under `~/marklab/jobs/crc-he-information-20261021` on Studio.
The extraction driver is
[`prepare_joint_embedding_orion.py`](../examples/public-cohorts/prepare_joint_embedding_orion.py).
It reads selected small arrays from existing NPZ files, without loading image embeddings,
executing upstream scripts or changing source files. Mini was also inspected; its data was
not needed for this run. The current Marklab executable and pinned worker ran locally.

- **Available material:** 40 sections from 39 independent HTAN participants. `CRC21` has no
  prepared feature file. The two `CRC33` sections belong to one participant and remain in the
  same fold, as specified by the existing `cohort_identity.json` mapping.
- **Pairing:** corrected-position, one-to-one H&E/ORION matches within 5 µm, in locally
  registered blocks. All included section registration summaries have `PASS` status. Raw
  rescaled CellViT coordinates are known to drift and were not used. The final adapter checked
  unique nonnegative IDs on both sides and finite match distances for all 400000 source sampled
  rows; the maximum distance was 4.999791 µm.
- **Sample:** 64 cells per section, selected without outcomes with seed 20261117 from the
  existing 10000-cell sample per section. This gives 2560 paired observations. No source rows
  were excluded by the adapter's finite/physical-feature checks. The upstream sample was itself
  random among matched, locally registered nuclei, without target stratification.
- **First view:** five log1p nuclear measurements (area, perimeter, eccentricity, solidity,
  circularity), five H&E PanNuke class indicators, and classification probability: 11 features.
- **Second view:** log1p counts of the five PanNuke classes within 50 µm, excluding the focal
  cell: five spatial features. These counts have no edge correction.
- **Outcome:** mean log1p raw Ki67 fluorescence over all 10000 source sampled cells per section,
  followed by an equal-section mean within each participant. Neither gated phenotypes nor IF
  measurements enter the predictor views. This predicts a sampled assay summary, not a clinical
  endpoint or the full-section mean.
- **Evaluation:** five outer and three inner participant folds, with outer sizes 8, 8, 8, 8,
  and 7. The smallest inner training split has 19 participants. Ridge penalties are
  `0.01, 0.1, 1, 10, 100`; the seed is 20261117. Scaling and representation fitting occur inside
  each training split. No cohort-wide fitted PCA is used.

## Rank failure and design amendment

The original three-dimensional design failed with
`learned representation collapsed or is rank deficient`; no evaluation artifact was published.
Training-only covariance inspection found nearly collinear learned coordinates. A two-dimensional
diagnostic fit also failed the rank guard. A one-dimensional diagnostic fit retained variation.

The dimension was changed to **one before inspecting held-out prediction scores**.
Features, target, sampling, folds, penalty grid and optimizer settings were unchanged. The collapse
guard was not weakened. The one-dimensional evaluation completed all folds. This amendment makes
the comparison exploratory rather than an untouched confirmatory benchmark.

## Executed results

Errors count each of the 39 participants once. Lower is better; units are log1p original
fluorescence units.

| Predictor | Held-out RMSE | Held-out MAE |
|---|---:|---:|
| Nuclear measurements | 0.154638 | 0.102542 |
| Spatial neighborhood counts | 0.152511 | 0.102283 |
| Concatenated original features | 0.151584 | 0.101561 |
| Shared representation | 0.153255 | 0.107048 |
| Original plus shared features | 0.151040 | 0.101135 |
| Linear kernel fusion | 0.153336 | 0.100240 |
| Training-target mean | 0.164401 | 0.111060 |

The shared representation did not outperform concatenation. Adding it to original features
changed RMSE by approximately 0.36%. These point estimates do not establish a practical or
statistically significant advantage. No uncertainty interval or external-site comparison was run.
The seven predictors are comparisons on one cohort and one outcome, not independent replications.

The public `fit` command also fitted a reusable model on outer-fold-zero's 31 training
participants. `transform` applied that model to 512 cells from its eight held-out participants.
An independent direct calculation from saved means, scales and weights agreed with all
shared vectors within 4.45e-16 absolute error (acceptance limit 1e-12).

## Reproduction

The adapter uses the existing Studio Python 3.9 / NumPy 2.0.2 environment. This example streams
the input locally without writing to Studio; shell noclobber preserves existing output files:

```sh
mkdir -p out/orion-joint
(
  set -C
  ssh studio '$HOME/marklab/env/python3.9/bin/python -B - \
    --root "$HOME/marklab/jobs/crc-he-information-20261021" \
    --identity "$HOME/marklab/jobs/crc-orion-he-20261020/cohort_identity.json" \
    --dimensions 1' \
    < examples/public-cohorts/prepare_joint_embedding_orion.py \
    > out/orion-joint/input.json 2> out/orion-joint/sampling.json
)

marklab multimodal joint-embedding evaluate \
  --input out/orion-joint/input.json --out out/orion-joint/evaluation.json \
  --timeout-seconds 300
```

Configure the local [pinned worker runtime](python-backends.md) first. The executed evaluation
used Python 3.12.9, NumPy 2.4.6, SciPy 1.18.1 and JAX 0.11.1. The final adapter reproduced the
executed one-dimensional input exactly by direct value comparison. Passing `--dimensions 3`
reconstructs the original design that failed the rank guard.

The executed artifacts are under `runs/joint-embedding-orion-2026-11-17/` in the working checkout:
original and amended inputs, sampling log, evaluation, and separate fold-zero fit/transform
inputs and outputs. These derived data are excluded from Git; the driver and this method record
are versioned. This check covers existing prepared features, not a rerun or independent validation
of upstream segmentation, classification, registration, or measurement extraction.
