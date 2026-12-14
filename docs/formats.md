# Input and output formats

Marklab reads cell tables, annotations, embeddings and image regions that other tools produce. You
supply the physical units, cell identities and patient membership; Marklab does not infer them
from a file name, pixel coordinates or an array named `spatial`. Any segmentation or embedding
model works once its output is mapped to one of these formats.

| Format | What Marklab does | Checked on |
|---|---|---|
| Cell CSV and Parquet | Reads the [quick start](../README.md#quick-start) columns; writes the kept cells to Parquet | 1,107 [Schürch](validation-schurch.md) cells round-trip exactly |
| Multiplex cell tables | Python `cell_table_slide`, or a CSV or Parquet file named in a version 2 [study recipe](multiplex-study.md) | Schürch: 138,567 cells, two markers, 70 fields |
| AnnData H5AD | `anndata_slide` imports an in-memory object whose coordinates you calibrate; no backed or lazy objects | An H5AD derived from the 1,107 Schürch cells reconstructs the slide exactly |
| Steinbock object CSVs | [`steinbock_csv_slide`](steinbock-import.md) joins intensities and regionprops on `Object` | Official eight-object IMC mock dataset, exact |
| MCMICRO quantification CSV | [`mcmicro_csv_slide`](mcmicro-import.md) reads one MCQuant table | nf-core tonsil CyCIF test output, 1,621 cells, exact |
| QuPath nucleus polygons | [`qupath_nuclei_slide`](qupath-import.md) imports classified single-ring polygons and can measure shape, spacing and H&E stain | One PUMA melanoma ROI: 168 nuclei, centroids within 1e-9 µm |
| GeoJSON windows | Reads Polygon and MultiPolygon geometry in micrometres | Synthetic shape, hole and boundary tests |
| Whole-slide image pixels | With the `wsi` feature, reads regions through `wsi-rs`; no writer | A [public Aperio SVS region](#public-image-check) equals OpenSlide's decode |
| NPY vectors from any model | Reads finite little-endian float32, row-major, 1 to 65,536 components, for [`bayes vector-semivariogram --vectors`](variograms.md#model-output-in-npy-format) | 3- and 2,560-component matrices, exact values |
| CellViT NPY and bundle (optional) | [Two readers](cellvit-import.md): a 1,280-column NPY, and the fixed `cellvit_he_bundle` version 1 | 128 STHELAR cells × 1,280 components, exact; the bundle on synthetic fixtures only |
| Embedding Arrow IPC and Parquet | Reads and writes Marklab's own [file layout](public-api.md#embedding-artifact-files); generic pyarrow schemas are rejected | 163,840 STHELAR values and 128 IDs round-trip exactly |

## Public image check

With the pinned `wsi-rs` 0.9.0 (`j2k` 0.13.1), Marklab decodes level-zero region
`(7000,8000,256,256)` of the public Aperio slide `JP2K-33003-1.svs` identically to OpenSlide. For
lossy codecs the test allows a per-channel difference of 24 and a mean difference of 2.5. The
slide is free to use and redistribute
([publisher's index](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/)); it is
not CC0.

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

## Formats that need your own mapping

Marklab does not read these directly. Map their cell tables to the cell CSV or Parquet input; the
[coverage table](capabilities.md#method-coverage) gives the status of each.

- QuPath projects, and QuPath objects other than nucleus polygons.
- CellViT `cells.json` and graph output, and HoVer-Net JSON (pixel coordinates, no calibration).
- MCMICRO outputs other than the MCQuant table.
- SpatialData and OME-Zarr: apply their coordinate transforms first.
- AnnData `obsm['spatial']` in image pixels, as in Squidpy's small test H5AD.
