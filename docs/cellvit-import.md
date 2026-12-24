# CellViT import

For other encoders use [CLI vectors](variograms.md#model-output-in-npy-format)
or [`EmbeddingNpyMatrix` and v2 provenance](public-api.md#embedding-artifact-files).

- `CellVitNpySummary`/`CellVitNpyMatrix` require 1,280 finite little-endian float32
  columns in row-major order. Bind IDs via `CellEmbeddingTable` before Arrow/Parquet export.
- `import_cellvit_he_bundle_bytes`, `_readers`, `_from_store` require v1 NPY,
  23-column CSV and manifest (`mpp=0.37744`, `graph_position_scale=0.662356930902925`).
  Synthetic tests only. No direct `cells.json`, `cells.pt`, graph or SpatialData import.

## Evidence

[STHELAR](https://www.ebi.ac.uk/biostudies/studies/S-BIAD2146)
(CC BY 4.0, [article](https://doi.org/10.1038/s41597-026-06937-6)).
[Range download](../examples/public-cohorts/validate_sthelar_cellvit.py) used
15,867,956/1,670,520,884 bytes, first 128/26,363 `heart_s0` CellViT-SAM-H nuclei.
[Client environment](qupath-import.md#evidence). New external directories or `--reuse-source`.

```bash
target/client-venv/bin/python examples/public-cohorts/validate_sthelar_cellvit.py \
  ../marklab-data/sthelar-raw ../marklab-data/sthelar-validation
```

```bash
MARKLAB_PUBLIC_STHELAR_INPUT="$PWD/../marklab-data/sthelar-validation" \
MARKLAB_PUBLIC_EMBEDDING_OUTPUT="$PWD/../marklab-data/sthelar-codec-check" \
  cargo +1.99.0 test --locked --package marklab --test embeddings \
  public_sthelar_vectors_round_trip_through_native_npy_arrow_and_parquet \
  -- --ignored --nocapture
```

All 163,840 values and 128 IDs exact through NPY, IPC and Parquet.
Missing checkpoint, v1 calibration, tumor mask and file identities require
synthetic provenance. Centroids use µm per
[Xenium](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs),
unspecified in Zarr.
