# Variograms

```text
gamma(bin) = sum_pairs ||z_i - z_j||² / (2 * number_of_pairs)
```

Unordered pairs in one calibrated frame. Empty bins unavailable. With `--weights`
supply one weight per in-bin pair only, weighting squared differences and replacing
the count with weight sum. Rotation invariant, scale and outlier sensitive.
Binning, density and pooled cell composition affect interpretation.

```bash
marklab bayes vector-semivariogram \
  --input cells.csv --bins distance_bins.csv \
  --maximum-pair-visits 1000000 --out variogram.json
```

CSV `object_id,x_um,y_um` plus ≥2 `embedding_*` columns. Bins
`bin_id,lower_um,upper_um`. Cap unordered visits. Output `marklab.vector_semivariogram`
v1. No model fit. For prediction see [kriging](structure-descriptors.md#ordinary-kriging-numerics-ordinary-kriging).

## Model output in NPY format

```bash
marklab bayes vector-semivariogram \
  --input cell_coordinates.csv --vectors embeddings.npy \
  --bins distance_bins.csv --maximum-pair-visits 1000000 --out variogram.json
```

Coordinates CSV only, same row order. Any model, row-major little-endian float32
(convert float16 first), 2–4,096 columns, ≤128 MiB. Matrix + converted rows + text
≤256 MiB. Names `embedding_0` through `embedding_(d-1)`. V2 adds `vectors_sha256`.

## Evidence

[Schürch](validation-schurch.md) reg001_A, 1,107 cells, CD3/CD20,
edges 0/10/25/50/100 µm. Summing `scikit-gstat==1.0.23` scalar curves gave
exact counts and scaled error 3.98e-15 (limit 1e-12). [Reference environment](categorical-cooccurrence.md#evidence).

```bash
target/spatial-reference-venv/bin/python examples/public-cohorts/compare_variograms.py \
  ../schurch-source ../variogram-comparison
```

Only unweighted observed vectors are Experimental. For scalar marks use
`marklab project scalar-variogram`. `marklab bayes projected-embedding-variograms` and
`bayes kernel-mark-correlation` restrict pairs to one `biological_unit`.
Separate unregistered slides even within patients.
