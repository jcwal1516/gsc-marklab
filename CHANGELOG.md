# Changelog

## Unreleased

Nothing is released yet. **Breaking**: an input, command or library signature that worked is
rejected or renamed. **Recomputes**: saved projects recompute the affected steps once.

### Added

#### Commands

- `pathology regional-assay`: capture membership, patient-held-out evaluation and H&E-only scoring.
- `bayes fit-uncertain-multitype-mark`: mark-interaction fits that propagate class uncertainty.
- `multimodal joint-embedding fit`/`transform`/`evaluate`: embeddings of paired numeric views.
- `spectrum preprocess` (crate `marklab-spectrum`): read, preprocess and bin Bruker flex MALDI-TOF
  or text spectra. Matches readBrukerFlexData 1.9.3 and MALDIquant 1.22.3.
- `spectrum feature-table`, `classifier fit`, `classifier predict`: Parquet feature tables and a
  calibrated logistic classifier for a binary label.
- `numerics categorical-co-occurrence`: class co-occurrence by radius (matches Squidpy).
- `numerics categorical-enrichment`: enrichment with exact null moments. Counts match Squidpy; Monte
  Carlo z-scores are not compared.
- `graph group-centrality`: group degree, closeness and clustering (matches Squidpy and NetworkX).
- Eight `numerics` commands, each with a version-1 `marklab.<name>` result, checked on CODEX data:
  - `hyperuniformity`: structure factor, `H` and `α` (structure-factor 2.2.1).
  - `landy-szalay`: two-point correlation against a supplied random catalog (TreeCorr 5.1.4).
  - `mapper-graph`: Mapper graph over a one-dimensional lens (KeplerMapper 2.1.0).
  - `mutual-information`: KSG estimate between two marks (scikit-learn 1.9.1, 59 of 60 cases).
  - `lacunarity-fractal-dimension`: box-counting dimension, lacunarity (lacunaritycovariance 1.1-9).
  - `bond-orientational-order`: k-atic order `ψ_k` (freud 3.6.1; its float32 values differ).
  - `ordinary-kriging`: kriging with leave-one-block-out checks (SciKit-GStat 1.0.23).
  - `morisita-dispersion`: Morisita and Smith-Gill indices (vegan 2.7-6).
- `bayes unbalanced-fused-gromov-wasserstein`: fused Gromov–Wasserstein with KL-relaxed marginals
  (POT 0.9.7.post1). The partial FGW `unbalanced_fgw_status` value changes.

#### Options, inputs and outputs

- `--patient-id` on `prepost`, `multimodal prepost` and `project marked-prepost` replaces the
  `case_id` match. **Breaking (library):** `PrePostResult` gains `declared_patient_id`.
- Multiplex study recipes gain version 2: a slide can name a cell table and a mask file instead of
  inline cells. Version 1 reads as before.
- `spectrum preprocess` bins by area with `"aggregate": "area"`; `"sum"` stays the default.
  **Breaking (library):** `BinSpec` and `BinnedSpectrum` gain `aggregate`.
- `pathology spatial-study` accepts a `support_rule` under which supported empty `g` bins are zeros.
- `pathology spatial-study` writes null curves to `null-curves.json`
  (`marklab.pathology_spatial_null_curves` version 1); GET 1.0-9 reproduces their ERL p-values.
- `multimodal spatial-latent-factor` accepts an SPDE prior (`latent_field.kind = "spde_alpha_two"`).
- `bayes vector-semivariogram --vectors` reads float32 NPY vectors and writes result version 2.
- Moran/Geary weight policy `binary_symmetric_including_isolates` keeps isolated cells in the test.
- Cross-K results gain directed cross-L curves and ERL bounds (`marklab.categorical-pair/2`).
- Result format 0.5 adds `xi_resolution`: whether the shell setting `xi_um` is at the eligible edge.

#### Python client and library

- Python client: `upstream_formats.mcmicro_csv_slide` (MCMICRO CSV), calibrated cell-table import
  and QuPath nucleus annotation import.
- Library: `marklab::cli::{native_runtime_provenance, report_recovery}` and `BackendContract::new`.
- This changelog and `CITATION.cff`.

### Changed

#### Renamed, replaced and incompatible

- **Breaking:** `microbio preprocess`/`feature-table` are `spectrum preprocess`/`feature-table`;
  `microbio fit-ast`/`predict-ast` are `classifier fit`/`predict`. Refit `marklab.ast-model` files.
- **Breaking:** `bayes advanced-cluster` fits a Bayesian Thomas cluster process and rejects the old
  heuristic inputs (`marklab.bayesian_thomas_cluster_model` version 1). Adds `advanced-cluster-sbc`.
- **Breaking:** results are [format 0.5](docs/result-format-0.5.md); 0.2 to 0.4 files are not read.
- **Breaking (library):** crate `marklab-microbio` is `marklab-spectrum`, `MicrobioError` is
  `SpectrumError`, and `conditional_multitype_mark_sensitivity::Scenario::scenario` is a `String`.

#### Results and numerics

- A feature that does not vary in a fit (`max|x − c| ≤ 1e-12 × max|x|`) is standardized to zero,
  left out and listed under `inactive_features`. Results change only for such inputs.
- `classifier fit` models can carry `inactive_features`; older binaries cannot read those.
- Blocked `cohort covariate-permutation` and `covariate-matrix-permutation` adjust for block, so
  blocked results change; documents are version 2 with `block_indicator_columns`.
- Kernel `g` with positive normalization but no pairs is zero, not unavailable. **Recomputes.**
- The unweighted sample-covariance correction is exactly `(n - 1)/n`, removing a last-digit error.

#### Project caches and stored formats

- **Recomputes:** project cache keys include the running build; after a rebuild or upgrade a project
  recomputes each step once instead of failing on a key conflict.
- **Recomputes:** editing shared worker code invalidates saved Python-backed results.
- **Recomputes:** marked-analysis and pre/post project nodes label their result format 0.5, not 0.4.
- Cell-embedding provenance version 2 describes any producer; version-1 CellViT files still read.

#### Stricter input validation (breaking)

- One identifier rule everywhere: nonempty, at most 255 UTF-8 bytes, no surrounding whitespace or
  control characters. IDs that were trimmed, truncated or let through are rejected.
- Cell tables reject an empty or padded `case_id`, `timepoint` or `protein`, and two `slide_id`
  values in one table (they were merged under the first).
- Repeated IDs are rejected in batch manifests, `multimodal analyze` tables and kriging targets.
- `marklab space` applies the slide checks of `marklab study` to a `multiplex_study_recipe`.
- SHA-256 text must be 64 lowercase hexadecimal characters.
- `multimodal hierarchical-factor` rejects an unknown `parent_id`; `mofa` and `dropout-robust` cap
  rows at 10,000 and `cohort repeated-freedman-lane` at 1,000,000.
- Duplicate-position checks treat -0.0 and +0.0 as the same coordinate.

#### Input limits, outputs and messages

- Inputs must be regular files; configuration, manifests, results and masks are capped at 16 MiB and
  cell tables read without a memory budget at 1 GiB.
- No command overwrites an existing output; the last holdouts (simulation, graph, `profile-plan`,
  `inspect-slide`, `smoke`, SPACE tables) now fail with `output already exists`.
- `cohort` commands read tables up to 512 MiB (was 16 MiB); the executable-hashing limit for project
  provenance is 4 GiB (was 1 GiB).
- `project scalar-variogram` honors `--memory-budget-mib` while loading cells.
- Patch-overlap table writers charge slightly less memory, so a near-miss write now succeeds.
- Parquet embedding tables charge the memory they need, for wide tables about a fifth of the earlier
  charge to write and half to read, so more tables fit a budget. Writing wide tables also takes about
  a quarter less memory.
- Parquet cell embedding tables hold up to 34,267,136 rows instead of 3,932,160. Larger tables fail
  with the limit in the message.
- Cell tables load about three times as fast from Parquet and nearly twice as fast from CSV. The
  nearest-neighbor search that follows takes as long as before.
- A small Parquet file can no longer take hundreds of megabytes through its embedded Arrow schema.
- Failures print as `Error: <message>`, not the Rust debug form; exit codes are unchanged.
- Configuration parse errors drop the `.: ` prefix, worker failures name the backend that ran, and
  `project` cohort and cell-patch commands use the direct commands' wording.

### Fixed

- Translation edge correction on axis-aligned rectangles uses the exact overlap formula; K changes
  by about 1e-9 relative on a public pattern. **Recomputes.**
- JSON numbers are read with correct rounding, so written floats reopen bit-exact. **Recomputes.**
- Adaptive SPDE fits reach the 2e-4 gradient limit even when SciPy stops on objective change, so
  some rejected fits now pass.
- Cell-patch complementarity treats rounding-level differences as ties (statistic 0, p-value 1).
- `cohort paired-permutation`, `paired-max-t` and `repeated-freedman-lane` no longer fail on a
  zero-spread sign-flip replicate.
- Component spectra use the configured permutation strata; conflicting source cell IDs and invalid
  probability rows are rejected.
- `multimodal matrix-factor`, `multiresolution-factor`, `spatial-latent-factor` and
  `spatial-matrix-factor` reject a short `values` or `observed` row instead of panicking.

### Validation against public data and reference implementations

- Maturity labels follow an evidence ladder (Research, Experimental, Core), not software age.
- `analyze` and `multimodal` enrichment: weekly shuffle calibration of size and power; a clone
  covering a quarter of a small window is rarely detected.
- Two-group Max-T: SciPy/NumPy, Schürch CODEX (35 patients) and Jackson IMC (100 patients); agrees.
- CSV-to-multiplex workflow: 138,567 Schürch cells in 70 fields; runs.
- Rectangular K/L and g: spatstat, public retinal patterns; agree. Cross-g matches independent pair
  sums, not spatstat's discretized curves.
- Reduced-sample F/G and J ratio: spatstat, public data; agree for the observed curves.
- Unweighted vector variogram: SciKit-GStat, 1,107 Schürch cells; agrees.
- `numerics categorical-enrichment`: imcRtools 1.16.0 and SPIAT 1.12.1, three CODEX spots; agree.
- File interchange: CSV/Parquet and AnnData (Schürch cells), Steinbock (its mock dataset), Aperio
  JPEG 2000 pixels (OpenSlide); agree.
- Embedding files: 128 STHELAR CellViT-SAM-H vectors through NPY, Arrow IPC and Parquet; exact.
- The R/spatstat/GET reference environment is pinned and added to the scheduled calibration job.

### Build, dependencies and CI

- Arrow 56 to 60 (60.1.0): newly written embedding tables get new content digests; older tables
  still read.
- The new crate `marklab-parquet` reads and writes Parquet instead of the `parquet` crate, which is
  no longer a dependency. Embedding files keep their bytes. Other Parquet outputs hold the same
  values without column statistics. A `UInt8` or `UInt16` value outside its type is now an error.
- `wsi-rs` 0.5.0 to 0.9.0 and `libz-sys` 1.1.29 to 1.1.33, resolving RUSTSEC-2026-0391, -0398, -0403
  and -0418; Aperio JPEG 2000 now decodes identically to OpenSlide.
- Integration tests build as 29 binaries, not 497, grouped under `tests/<group>/`:
  `--test graph_heat_cli` is now `--test graph graph_heat_cli::`.
- `sha2` is compiled optimized in debug builds; pull-request CI runs backend tests in six shards and
  calibration tests run weekly; workflow actions and lint tooling are pinned.
- Code is organized into domain crates with namespaced Rust APIs and one CLI command tree.
