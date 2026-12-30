# Input and output formats

Supply units, cell IDs and patient membership. Apply SpatialData/OME-Zarr transforms
and calibrate pixel coordinates (including `obsm['spatial']` in Squidpy’s small H5AD).

- [CSV or Parquet](../README.md#use-your-own-data) → retained Parquet rows.
  For multiplex data use `cell_table_slide` or [file-backed slides](multiplex-study.md#file-backed-slides-version-2).
- [AnnData](multiplex-study.md#python-client) → `anndata_slide`, in memory only.
- [Steinbock](steinbock-import.md) · [MCMICRO MCQuant](mcmicro-import.md) ·
  [QuPath nuclei](qupath-import.md) · [QuPath architecture](pathology-architecture.md#recipe).
  Convert other outputs, projects and uncalibrated HoVer-Net JSON to cell tables first.
- GeoJSON MultiPolygon in µm (wrap a single Polygon). Synthetic boundary and hole checks.
- NPY widths for [Rust](public-api.md#embedding-artifact-files) 1–65,536,
  [CLI](variograms.md#model-output-in-npy-format) 2–4,096. Exact 3- and 2,560-component
  checks. [CellViT](cellvit-import.md) · [Arrow/Parquet profile](public-api.md#embedding-artifact-files).

## Public image check

`wsi` reads regions only (`wsi-rs` 0.9.0, `j2k` 0.13.1). The level-zero
Aperio region below matched OpenSlide exactly. Lossy errors must stay within 24 per channel and 2.5 on average. [Redistributable slide, not CC0](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/).

```bash
python3 examples/public-cohorts/download_wsi.py --out ../marklab-data/aperio
openslide-write-png ../marklab-data/aperio/JP2K-33003-1.svs \
  7000 8000 0 256 256 ../marklab-data/aperio/openslide-region.png
MARKLAB_PUBLIC_APERIO_SVS="$PWD/../marklab-data/aperio/JP2K-33003-1.svs" \
MARKLAB_PUBLIC_APERIO_ORACLE_PNG="$PWD/../marklab-data/aperio/openslide-region.png" \
  cargo +1.99.0 test --locked --package marklab --features wsi,cli \
  --test wsi_integration public_aperio_jp2k_region_matches_openslide_oracle \
  -- --ignored --exact --nocapture
```
