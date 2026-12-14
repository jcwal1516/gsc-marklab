# CellViT embedding import

Marklab has two optional readers for CellViT output. Other encoders do not need them: use
`EmbeddingNpyMatrix` or the [spatial-vector CLI input](variograms.md#model-output-in-npy-format),
and version 2 provenance for [stored embeddings](public-api.md#embedding-artifact-files).

| Reader | Input |
|---|---|
| `CellVitNpySummary`, `CellVitNpyMatrix` | A finite, little-endian, row-major `float32` NPY matrix with exactly 1,280 columns. Bind its rows to cell IDs in a `CellEmbeddingTable`, then write Arrow IPC or Parquet. |
| `import_cellvit_he_bundle_bytes`, `_readers`, `_from_store` | The `cellvit_he_bundle` version 1 profile of one pipeline: the NPY, a 23-column CSV and a manifest with fixed `mpp = 0.37744` and `graph_position_scale = 0.662356930902925`. |

## Evidence

[`validate_sthelar_cellvit.py`](../examples/public-cohorts/validate_sthelar_cellvit.py) fetches the
first 128 of 26,363 published CellViT-SAM-H nucleus embeddings (1,280 components) of slide
`heart_s0` from STHELAR ([BioStudies S-BIAD2146](https://www.ebi.ac.uk/biostudies/studies/S-BIAD2146),
CC BY 4.0, [article](https://doi.org/10.1038/s41597-026-06937-6)) by HTTP byte range: 15,867,956
of the archive's 1,670,520,884 bytes. The NPY it writes equals the published `float32` values
exactly, and all 128 cell IDs match the published cell table.

```bash
target/client-venv/bin/python examples/public-cohorts/validate_sthelar_cellvit.py \
  ../marklab-data/sthelar-raw ../marklab-data/sthelar-validation
```

Both directories must be new and outside the checkout; `--reuse-source` rechecks an earlier
download. The ignored test below then reads that NPY with `CellVitNpyMatrix`, writes Arrow IPC and
Parquet files, and reads all 163,840 values and 128 IDs back exactly.

```bash
MARKLAB_PUBLIC_STHELAR_INPUT="$PWD/../marklab-data/sthelar-validation" \
MARKLAB_PUBLIC_EMBEDDING_OUTPUT="$PWD/../marklab-data/sthelar-codec-check" \
  cargo +1.99.0 test --locked --package marklab --test embeddings \
  public_sthelar_vectors_round_trip_through_native_npy_arrow_and_parquet \
  -- --ignored --nocapture
```

## Limits

- STHELAR does not publish the checkpoint file, so these vectors cannot be stored with a complete
  `CellEmbeddingProvenance`. The round-trip test uses synthetic provenance.
- The version 1 bundle is tested on synthetic fixtures only. Its calibration, tumor mask and
  `cells.json`/`cells.pt` identities cannot be recovered from the STHELAR tables.
- The STHELAR centroids are in micrometres by the
  [Xenium output specification](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs);
  the Zarr metadata does not state a unit.
- Marklab does not read CellViT's `cells.json` or `cells.pt`, or SpatialData archives, directly.
