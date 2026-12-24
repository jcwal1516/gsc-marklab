# Public Rust API

[`src/lib.rs`](../src/lib.rs) is the 0.x semver surface. [Result JSON](result-format-0.5.md)
has stricter compatibility. Match `MarklabError` variants on failure. Successful runs
may have [unavailable fields](result-format-0.5.md#rules).

## Crate root

- `PatternLoader` reads [cell tables and masks](../README.md#use-your-own-data) with
  retention diagnostics. In memory use `Pattern`, `PatternMeta` and `TumorWindow`.
- `AnalysisEngine` takes [`AnalysisConfig`](../examples/config.toml).
  `MarkedAnalysisRun` retains computed data for `OutputWriter`. Only `written` means success.
- `analyze_declared_scalar_pattern` adds identity, frame, measurement status and provenance.
  Declared pre/post and prevalence comparisons require matching mark identity, label,
  measurement status, routing and threshold.
- `MultimodalEngine` registers H&E and IHC, matches cells and builds the spatial graph.
  Keep `MultimodalAnalysisRun` for null sensitivity, per-landmark residuals, extrapolation and landmark
  hull availability omitted from JSON.
- `compare_*_prepost_for_patient` declares one lesion of one `PatientId` in place of the
  case ID check. [Comparison fields](result-format-0.5.md#comparison-prepostresult).
- `SlideReader` (`wsi`) checks size limits before [decoding](../SPEC.md#whole-slide-images).

## Modules

Find `*AnalysisNode` beside each cacheable method. Config and result enum spellings are wire contracts.

- `spatial` for point patterns, `marks` for mark statistics and `MarkTable`, `compartments`
  for partitions, mixing, contact, fragmentation and interfaces.
- `autocorrelation::summarize_assay_spatial` omits cells missing the marker.
- `structure::*_from_json` and `marks::{mutual_information_from_json, partial_information_decomposition_from_json}`
  return method-specific v1 results. [Descriptors](structure-descriptors.md) · [SPACE](space.md)
- `pathology` exposes analysis and publication separately. [Multiplex file inputs](multiplex-study.md#file-backed-slides-version-2).
- `workflow` owns scheduling, project artifacts and the marked pre/post DAG.
  Preserve the environment and PATH set by [`backend::python_backend_command`](python-backends.md#settings).

## Spatial autocorrelation weights

`GlobalMoranWeightPolicy` rejects isolates under `BinarySymmetric` and `RowStandardized`.
`BinarySymmetricIncludingIsolates` keeps zero-weight rows in n, mean, variance and
permutations. Prespecify weights because
dropping isolates selects on local density.

Example with positions `0,1,2,3,10`, radius 1.1 and values `1,2,4,8,16`.

| Convention | Moran I | Geary C |
|---|---:|---:|
| Binary including isolates | 113/372 | 35/372 |
| Row-standardized reference | 601/1984 | 295/2976 |
| Drop isolate | 29/115 | 42/115 |

Match esda 2.9.0 `Moran`/`Geary` with `transformation="B"` (default row-standardized)
or [spdep](https://r-spatial.github.io/spdep/reference/nb2listw.html) with binary
`style="B"`, `zero.policy=TRUE` and `adjust.n=FALSE`. [Recipe names](multiplex-study.md#method).

## Embedding artifact files

- `EmbeddingNpyMatrix` and `EmbeddingNpySummary` accept finite row-major little-endian
  float32 with 1–65,536 components. `CellEmbeddingTable::from_rows` accepts any positive width.
- `CellEmbeddingTensorContract::new` records dimension, pooling, normalization,
  ≤256 channels, modality and stain in provenance v2. No re-pooling or normalization.
  [CellViT](cellvit-import.md) bundles alone require the fixed v1 profile.
- `publish_columnar`, `verify_columnar`, `read_columnar` and `with_verified_columnar_reader`
  require Marklab Arrow IPC or Parquet. Generic pyarrow fails. Parquet `created_by`
  must equal `marklab-embeddings/0.1.0 parquet-56.2.1 profile-v1`.

## Workspace crates

[Manifests and features](../Cargo.toml) · [Crate sources](../crates).
`marklab_bayes::protocol` holds model messages. `marklab_bayes` re-exports
`marklab_core::backend` worker types with `WorkerError` as `BayesError`.
