# Variograms of tissue measurements

A semivariogram shows how dissimilar cell measurements become as the distance between cells
grows. `marklab bayes vector-semivariogram` computes it for a feature vector; despite the
`bayes` prefix it fits no model. `marklab project scalar-variogram` handles one scalar mark
and `marklab bayes projected-embedding-variograms` handles projected embeddings. The
unweighted vector curve is Experimental; the other variants are Research
([tiers](capabilities.md)).

```text
gamma(bin) = sum_pairs ||z_i - z_j||² / (2 * number_of_pairs)
```

The sum runs over the unordered cell pairs in the distance bin. Rotating the features leaves
the value unchanged; rescaling them does not. With `--weights`, the sum of pair weights
replaces the pair count.

```bash
marklab bayes vector-semivariogram \
  --input cells.csv --bins distance_bins.csv \
  --maximum-pair-visits 1000000 --out variogram.json
```

| Argument | Content |
| --- | --- |
| `--input` | CSV with `object_id,x_um,y_um` and at least two `embedding_*` columns, in micrometers |
| `--bins` | CSV with `bin_id,lower_um,upper_um` |
| `--weights` | Optional pair weights |
| `--maximum-pair-visits` | Limit on the unordered pairs visited |
| `--out` | `marklab.vector_semivariogram` JSON; a bin with no pairs is unavailable |

## Model output in NPY format

Features from any model can instead come from a row-major little-endian float32 NPY matrix
with 2 to 4,096 columns, at most 128 MiB:

```bash
marklab bayes vector-semivariogram \
  --input cell_coordinates.csv --vectors embeddings.npy \
  --bins distance_bins.csv --maximum-pair-visits 1000000 --out variogram.json
```

`--input` then holds exactly `object_id,x_um,y_um`, one row per matrix row in the same
order. Features are named `embedding_0` through `embedding_(d-1)`. Export one vector per
object, at the width the model writes, and convert float16 to float32 first. The result is
version 2 and records the NPY digest in `vectors_sha256`; a CSV-only run writes version 1.

## Evidence

On 1,107 Schürch CODEX cells (field A-reg001, CD3 and CD20, bins 0, 10, 25, 50, 100 µm), the
curve equals the sum of SciKit-GStat 1.0.23 scalar variograms with exact bin counts and a
scaled error of 3.98e-15 (tolerance `1e-12`).

```bash
target/spatial-reference-venv/bin/python examples/public-cohorts/compare_variograms.py \
  ../schurch-source ../variogram-comparison
```

The environment needs `scikit-gstat==1.0.23`. [The cohort example](validation-schurch.md)
explains how to download the source.

## Limits

- Coordinates must share one calibrated frame. Binning and cell density change the pairs.
- Squared differences emphasize large-range features and outliers. Scale features first.
- A pooled curve mixes cell composition with spatial variation within a cell type.
- No model is fitted. To predict from a variogram model you supply, see
  [ordinary kriging](structure-descriptors.md#ordinary-kriging-numerics-ordinary-kriging).
- Projected variograms and `bayes kernel-mark-correlation` pool pairs only within one
  `biological_unit`. Analyze unregistered slides of one patient separately.
