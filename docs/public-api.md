# Public Rust API

The supported Rust API is what `src/lib.rs` exports: core analysis types at the crate root and
method families in public modules. The crate is pre-1.0 and follows semver rules for 0.x. The
JSON in `result.json` is a separate, stricter format ([result format 0.5](result-format-0.5.md)).

## Modules

| Module | Contents |
|---|---|
| `marklab::spatial` | K/L functions, pair correlation, cross-type pair correlation, nearest-neighbor spacing, arbitrary-window Poisson likelihood |
| `marklab::marks` | Categorical, continuous, ordinal, probability and soft-class mark statistics, mark-weighted K, neighborhood composition, mark columns, [co-occurrence](categorical-cooccurrence.md), [enrichment](categorical-enrichment.md), mutual information, [partial information decomposition](partial-information-decomposition.md) |
| `marklab::autocorrelation` | Global Moran and Geary, local multivariate Moran, scalar variograms, per-marker assay summaries |
| `marklab::structure` | [Structure descriptors](structure-descriptors.md) and [nematic orientation](nematic-orientation.md) |
| `marklab::compartments` | Compartment partitions; cell-mixing, contact, fragmentation and interface analyses |
| `marklab::embeddings` | Cell, patch, region and slide embedding artifacts, their readers and writers, embedding analyses |
| `marklab::space` | [SPACE](space.md) |
| `marklab::workflow` | Workflow graphs, the local scheduler, saved projects and their artifact store, the marked pre/post DAG |
| `marklab::pathology` | [Pathology maps](pathology-maps.md), [architecture](pathology-architecture.md), [studies](pathology-studies.md) and [multiplex studies](multiplex-study.md) |
| `marklab::backend` | Locating the pinned [Python backend](python-backends.md) |

Each method's workflow node (`*AnalysisNode`), which saved projects run and cache, is exported
next to the method.

## Crate root

| Items | Purpose |
|---|---|
| `AnalysisEngine`, `MarkedAnalysisRun` | Run the label-shuffling analysis on one section; the run keeps computed data so files can be written without recomputing |
| `Pattern`, `PatternMeta`, `TumorWindow` | Build a set of cells and their region in memory |
| `PatternLoader`, `PatternLoadResult`, `PatternLoadDiagnostics`, `TumorMask` | Read a CSV or Parquet cell table and a tissue mask into a `Pattern`, with a report of kept rows |
| `AnalysisEngine::analyze_declared_scalar_pattern`, `DeclaredMarkedAnalysisRun` | The same analysis for marks that carry identity, coordinate frame, measurement status and provenance (`marks::DeclaredScalarPatternInput`) |
| `AnalysisConfig` and its `*Section` structs | The TOML configuration ([`examples/config.toml`](../examples/config.toml)) |
| `ComponentMode`, `PermutationStratum`, `RegistrationTransform`, `NeighborhoodNullModel`, `ThreadSetting` | Configuration enums; their serialized names are part of the configuration format |
| `MultimodalEngine`, `MultimodalInput`, `MultimodalAnalysisRun` | Align an H&E and an IHC section, match cells, build the neighbor graph and analyze |
| `HeCell`, `IhcCell`, `FusedCell`, `CellSection` | Input cells per stain and the matched cells |
| `LandmarkPair`, `Transform2D`, `TransformKind` | Alignment landmarks and the fitted rigid or affine transform |
| `SpatialGraph`, `SpatialEdge` | The neighbor graph of a multimodal run |
| `NullModelSensitivityResult`, `RegistrationResidual`, `RegistrationExtrapolation`, `CellExtrapolationRecord`, `LandmarkHullAvailability` | Multimodal run data that `result.json` does not repeat |
| `compare_marked_prepost`, `compare_multimodal_prepost`, `compare_multimodal_prepost_with_margin` | Compare two finished analyses, such as before and after treatment |
| `compare_marked_prepost_for_patient`, `compare_multimodal_prepost_for_patient` | The same when the caller declares that both sections sample one lesion of a `PatientId`; the declaration replaces the `case_id` match |
| `compare_declared_marked_prepost`, `compare_declared_marked_prevalence` | Compare two declared-mark analyses; a mismatch in mark identity, label, measurement status, routing or threshold is an error |
| `ResultDocument`, `AnalysisResult`, `Provenance`, `RESULT_FORMAT_VERSION` | The `result.json` document; only the current version is read |
| `MarkedPatternResult`, `MultimodalResult`, `PrePostResult` and their field types | [Result contents](result-format-0.5.md) |
| `AnalysisSection<T>`, `AnalysisStatus`, `StatusFlag`, `Interpretation` | The availability wrapper around each optional measurement, and run state |
| `OutputWriter`, `OutputManifest`, `ArtifactStatus` | Write a result and its files. The output directory appears only when complete; `written` is the only success state. |
| `MarklabError`, `Result` | The error type; match on variants, not on message text |
| `SlideReader`, `SlideOpenOptions`, `SlideMetadata`, `RegionRequest`, `RgbaRegion`, `PlaneSelection` | `wsi` feature: open a slide, check a region request against size limits before decoding, extract RGBA pixels |
| `ObservationWindow2D`, `ObservationWindowLimits` | A polygon or multipolygon observation window |
| `CellId`, `PatientId`, `SlideId`, `CohortHierarchy`, `CoordinateFrame`, `MeasurementStatus` and related types | Identifiers, hierarchy and coordinate frames from `marklab-data` |

A failed computation returns `Err(MarklabError)`. It is never reported as `insufficient_data` or
as a placeholder number.

## Method modules

| Items | Purpose |
|---|---|
| `marks::{AssayMarkDeclaration, AssayMarkValues, ScalarMarkColumn, MarkTable}` | Named marker columns on a cell table: numbers, yes/no readings or categories, possibly missing |
| `autocorrelation::summarize_assay_spatial` | Moran's I and Geary's C for one marker on one slide; cells missing the marker are left out |
| `pathology::{analyze_multiplex_study, execute_multiplex_study, execute_multiplex_study_file, publish_multiplex_study}` | Run a marker panel across slides and patients, as `marklab study` does. The `_file` form resolves a version 2 recipe's paths relative to the recipe. |
| `pathology::{analyze_pathology_maps, analyze_pathology_architecture, analyze_pathology_composition, analyze_pathology_spatial_study, analyze_pathology_scan}` and the matching `publish_*` | The pathology workflows |
| `structure::*_from_json`, `marks::mutual_information_from_json`, `marks::partial_information_decomposition_from_json` | Descriptors that take a JSON request and return their own version-1 result |
| `backend::{python_backend_assets_root, python_backend_interpreter, python_backend_cache, python_backend_command}` | Find the Python worker files, interpreter and compile cache, and build the worker command. The command clears the environment and sets `PATH` to system directories or `MARKLAB_BACKEND_PATH`; keep those settings. |

Result fields with a fixed vocabulary are enums with fixed serialized names, for example
`marks::MarkNullModel`, `spatial::EdgeCorrection`, `marklab_core::backend::{ClaimStatus, FitState}`
and `marklab_core::vocabulary::{StatisticalUnit, NullHypothesis}`.

## Spatial autocorrelation weights

`autocorrelation::GlobalMoranWeightPolicy` decides what happens to a cell with no neighbor:

| Policy | Isolated cells |
|---|---|
| `BinarySymmetric`, `RowStandardized` | Rejected |
| `BinarySymmetricIncludingIsolates` (recipe value `binary_symmetric_including_isolates`) | Kept: their graph rows are zero, but their values count in the mean, variance, sample size and permutation population |

A graph with no edges is unavailable. Choose the policy before comparing groups: dropping
isolates changes the sampled population with local cell density. An extreme value on an isolated
cell still shifts the global mean and variance.

The including-isolates convention matches esda 2.9.0 `Moran` and `Geary` with
`transformation="B"` (esda defaults to row-standardized weights). For cells at `0,1,2,3,10`,
radius `1.1` and values `1,2,4,8,16`, both give `I=113/372` and `C=35/372`. Row-standardized
weights give `I=601/1984` and `C=295/2976`; dropping the isolated cell gives `I=29/115` and
`C=42/115`. spdep matches only with `zero.policy=TRUE` and `adjust.n=FALSE`.

## Embedding artifact files

| Items | Purpose |
|---|---|
| `marklab_embeddings::analysis::{EmbeddingSpatialPoint, VectorSemivariogramSpec}` | Vectors from any model, with physical coordinates and feature order |
| `embeddings::{EmbeddingNpyMatrix, EmbeddingNpySummary}` | Read finite, row-major, little-endian float32 NPY matrices with 1–65,536 components |
| `embeddings::CellEmbeddingTable::from_rows` | Build a cell embedding table of any positive dimension |
| `embeddings::CellEmbeddingTensorContract::new`, `CellEmbeddingProvenance` | State a model's dimension, pooling, normalization, input channels (at most 256), modality and stain; written as provenance version 2. Marklab does not normalize or pool the values again. |
| `CellEmbeddingTensorContract::rgb_he_raw`, `CellVitNpyMatrix`, `import_cellvit_he_bundle_*` | The fixed CellViT profile (provenance version 1); only CellViT bundles need it |
| `publish_columnar`, `verify_columnar`, `read_columnar`, `with_verified_columnar_reader` | Write, check and read Arrow IPC or Parquet tables; failures are `ColumnarError` and `ColumnarPublicationError` |

The Arrow IPC and Parquet files are Marklab's own storage format, not an interchange format. The
readers accept only Marklab's fixed physical profile, which for Parquet includes the `created_by`
string `marklab-embeddings/0.1.0 parquet-56.2.1 profile-v1`. Files from other tools such as
pyarrow are rejected. Load vectors from other tools through the input types above.

## Workspace crates

| Crate | Contents |
|---|---|
| `marklab_graph` | Graph-signal energies, restricted permutation tests, [group centrality](group-centrality.md) |
| `marklab_transport` | Balanced, unbalanced and partial Sinkhorn transport; fused Gromov–Wasserstein alignment |
| `marklab_prediction` | Grouped conformal prediction, late fusion, mixtures of experts, region retrieval, [kernel fusion](multimodal-kernel-fusion.md), the [calibrated binary classifier](classifier.md) |
| `marklab_embeddings::analysis` | Spatial embedding curves, kernel and multiscale similarities, cross-modal covariance, factor models, cell/patch complementarity |
| `marklab_simulation` | Thomas and Matérn cluster simulation, Thomas minimum-contrast estimation, [phase-field simulation](phase-field.md) |
| `marklab_spectrum` | Bruker flex and text spectrum readers, preprocessing and binning ([spectrum preprocessing](spectrum-preprocessing.md)) |
| `marklab_bayes` | Bayesian model requests and results (`protocol`); re-exports the worker types of `marklab_core::backend`, with `WorkerError` as `BayesError` |
| `marklab_numerics` | `sigmoid`, `clipped_logit`, `all_finite`, `summation::FiniteNeumaierSum` and `evaluate_stable_primitives`, whose unweighted covariance uses the `n - 1` denominator |
| `marklab_core` | Shared identifiers, vocabularies and `derive_simulation_seed` |
