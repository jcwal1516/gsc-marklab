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
- Library: `marklab_core::{splitmix64, derive_seed_in_namespace, unit_interval}` and
  `marklab_numerics::{extreme_rank_length_envelope_with_eligibility, signed_frequency}`.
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
- **Breaking (library):** the classical, nearest-space, isotropic and translation result documents
  are `SpatialResultDocument<A>`, their identities `SpatialWorkflowIdentity` and
  `SpatialCacheStatus`. Cohort `Blocked*Result` types are `BlockedResult<T>` with public fields.
  `MultiscaleBaseKernel` is `EmbeddingKernelKind`; `marklab_topology::sha256_hex` is
  `marklab_core::backend::sha256_hex`.
- **Breaking (library):** `marklab_bayes` computes agreement, prior sensitivity and calibration once
  for all models. The per-model `*Agreement*` and `*Sensitivity*` types of the patient and gridded
  models are `cross_check::{AgreementReport, SensitivityReport}` over a `CheckedModel`, those of the
  replicated LGCP and conditional-mark models are in `protocol::replay_agreement`, and calibration
  requests take `SbcControls`. Reports keep their fields; a few change the order of JSON keys.

#### Results and numerics

- A feature that does not vary in a fit (`max|x − c| ≤ 1e-12 × max|x|`) is standardized to zero,
  left out and listed under `inactive_features`. Results change only for such inputs.
- `classifier fit` models can carry `inactive_features`; older binaries cannot read those.
- Blocked `cohort covariate-permutation` and `covariate-matrix-permutation` adjust for block, so
  blocked results change; documents are version 2 with `block_indicator_columns`.
- Kernel `g` with positive normalization but no pairs is zero, not unavailable. **Recomputes.**
- The unweighted sample-covariance correction is exactly `(n - 1)/n`, removing a last-digit error.
- Permutation p-values count relabelings that tie the observed statistic in exact arithmetic. Rounding
  hid some of them, so p-values rise for small or tied data, and for local Moran on discrete marks at
  any size. Covers the `cohort` tests, graph smoothness and spectrum null, causal interference, Moran,
  Geary, local Moran (and `pathology maps` labels), SPACE, cross-modal covariance, the pathology scan,
  mutual information and `analyze`. Library: `marklab_core::Enclosure`.
- Global envelopes rank curves that differ only by rounding as tied, which can change `p_global`,
  depths and bounds. Library: `marklab_numerics::extreme_rank_length_envelope_with_rounding` and
  `tie_classes`.
- `simulate evolve-interface` and `mechanistic-tissue`: a positive curvature weight smooths the
  interface. It roughened it and could diverge, so results with a nonzero weight change.
- `space trans` reports a grouping factor with one level as `degenerate_null`, not rounding noise.
- `pathology regional-assay` finds every displaced tile pair at any pixel size, and point-set
  generators no longer add about 690 nats of held-out likelihood per coordinate on the window edge.

#### Project caches and stored formats

- **Recomputes:** project cache keys include the running build; after a rebuild or upgrade a project
  recomputes each step once instead of failing on a key conflict.
- **Recomputes:** editing shared worker code invalidates saved Python-backed results.
- **Recomputes:** marked-analysis and pre/post project nodes label their result format 0.5, not 0.4.
- `project` commands without a Python backend also store results up to 128 MiB. They failed after
  computing when the stored result passed 1 MiB.
- Cell-embedding provenance version 2 describes any producer; version-1 CellViT files still read.

#### Stricter input validation (breaking)

- One identifier rule everywhere: nonempty, at most 255 UTF-8 bytes, no surrounding whitespace or
  control characters. IDs that were trimmed, truncated or let through are rejected.
- Cell tables reject an empty or padded `case_id`, `timepoint` or `protein`, and two `slide_id`
  values in one table (they were merged under the first).
- Repeated IDs are rejected in batch manifests, `multimodal analyze` tables and kriging targets.
- `marklab space` applies the slide checks of `marklab study` to a `multiplex_study_recipe`.
- SHA-256 text must be 64 lowercase hexadecimal characters.
- Parquet cell tables with a missing value in a required column are rejected. It was read as 0 or false.
- Region retrieval rejects query columns that differ from the training columns in name or order, and
  invalid query region, patient or site IDs, which could bypass the leakage policy.
- Active design rejects candidates with zero or negative cost or information.
- `multimodal hierarchical-factor` rejects an unknown `parent_id`; `mofa` and `dropout-robust` cap
  rows at 10,000 and `cohort repeated-freedman-lane` at 1,000,000.
- Duplicate-position checks treat -0.0 and +0.0 as the same coordinate.
- `bayes` beta-binomial group and gender models and replicated LGCP fits apply the sampling rules of
  the other models: at least two chains and a finite target acceptance in range. The beta-binomial
  models also apply the identifier rule to group and gender names.
- `bayes` results with negative diagnostics, inverted intervals, altered observed summaries or
  sampling that differs from the request are rejected, fresh or read back from a project.
- `bayes` sensitivity commands fail if an input changes between scenarios or before publication.
- `bayes` fits need E-BFMI of at least 0.3 and bulk and tail ESS of at least 400 to count as
  converged. Conditional-mark models used 0.2 and joint location models an ESS of 100. The
  Thomas-cluster fit keeps its own limits.
- `bayes` backend agreement compares each difference with the larger of the minimum tolerance and
  the allowed multiple of its MCSE, as documented; replicated LGCP agreement was looser.
- **Breaking:** point-process and conditional-mark agreement reports say `diagnostic_only_...` when
  the backends disagree or a fit did not converge, as the other models did. Two converged fits that
  disagree are `complete` with `diagnostic_only_backend_disagreement`; the status
  `diagnostic_only_disagreement_or_nonconvergence` is gone.
- `bayes` calibration recomputes rank histograms, coverage and p-values from the replicates for every
  model; the newer models only had their ranges checked.
- Python workers check source digests, timeouts and prior settings before fitting.

#### Input limits, outputs and messages

- Inputs must be regular files; configuration, manifests, results and masks are capped at 16 MiB and
  cell tables read without a memory budget at 1 GiB.
- No command overwrites an existing output; the last holdouts (simulation, graph, `profile-plan`,
  `inspect-slide`, `smoke`, SPACE tables) now fail with `output already exists`.
- `analyze`, `multimodal analyze`, `classical`, `nearest-space`, `classifier fit` and direct commands that
  can start a Python worker refuse a taken or repeated output before the work starts.
- `cohort` commands read tables up to 512 MiB (was 16 MiB); the executable-hashing limit for project
  provenance is 4 GiB (was 1 GiB).
- `project scalar-variogram` honors `--memory-budget-mib` while loading cells.
- `--memory-budget-mib` counts the envelope workspace of classical, nearest-space, and isotropic and
  translation K/L runs, so runs that exceeded the budget unnoticed are refused. The recorded
  `estimated_storage_bytes` of the last three rises. Older results still read.
- A project opens whatever the size of the results it holds. Commands with a small result limit or
  `--memory-budget-mib` refused a project that held one larger result.
- `project` commands with a Python backend store results of any size the worker may return. Most
  failed after the backend had run when the stored result passed 1 MiB, such as patient hierarchies
  with thousands of patients and dense `witness-persistence-bottleneck-stability` inputs.
- `bayes` hierarchical-normal and Student-t fits refuse, before sampling, inputs whose result could
  exceed the 16 MiB a worker may return (about 44,000 patients with short IDs).
- Patch input normalization accepts canonical decimals longer than 64 bytes, as cells already did.
- `bayes` workers read the largest request the command accepts, so big point-process, Strauss,
  hierarchical, conditional-mark and joint-location inputs no longer fail in the worker.
- `bayes` workers enforce the output limit in the request. It rises from 1 MiB to 12 MiB for
  meta-analysis and 15 MiB for patient hierarchies.
- Patch-overlap table writers charge slightly less memory, so a near-miss write now succeeds.
- Parquet embedding tables charge the memory they need, for wide tables about a fifth of the earlier
  charge to write and half to read, so more tables fit a budget. Writing wide tables also takes about
  a quarter less memory.
- Parquet cell embedding tables hold up to 34,267,136 rows instead of 3,932,160. Larger tables fail
  with the limit in the message.
- Cell tables load about three times as fast from Parquet and nearly twice as fast from CSV. The
  nearest-neighbor search that follows takes as long as before.
- A small Parquet file can no longer take hundreds of megabytes through its embedded Arrow schema.
- Failures print as `Error: <message>`, not the Rust debug form. Exit codes are unchanged, except that
  an unknown `--curve`, `--mean-policy` or `--field-policy` is now a usage error (2, not 1).
- Pair-plan, Moran-weight, compartment and variogram digests no longer need several times the memory
  of the data they cover. Laplace and SMC predictive checks use bounded memory.
- Point-in-window tests on detailed outlines, the anisotropy permutation test, topology stability,
  witness landmarks and atlas perturbations are faster. Results are unchanged.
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
- Durable projects reopen after a crash during a ledger append or before the first head is written.
- `simulate mechanistic-tissue` no longer fails in the interval after an agent is born.
- `bayes normal-mean-smc` no longer fails when chains temper in different numbers of stages.
- `bayes fit-correlated-replicated-arbitrary-window-multitype-lgcp` no longer rejects its own result when
  the reference type does not sort first.
- `bayes arbitrary-window-lgcp-quadrature-sensitivity` accepts a total budget above 1,000,000, and event
  membership files may list events in any order.
- Gridded Bayesian models count events just below the window maximum in the last cell. They could end
  the command or land in the next row.
- `bayes car-density --mode proper` fails on a non-finite density instead of writing `null`, beta-binomial
  calibration accepts a simulated probability of 1, and extreme Thomas draws no longer end the run.
- `project test-cell-patch-complementarity` accepts cohorts above about 620 patients, and
  `project local-multivariate-moran` no longer fails for some permutation counts, such as 48.
- The territory overlay is drawn correctly for slides whose coordinates do not start at zero, and
  `pathology scan` figures show the tissue when the window is a FeatureCollection.
- The Beta posterior diagnostic names the grouping it used, and `OutputManifest` reports a group as
  written when any of its files was.
- Isotropic and translation project commands record the hash of the bytes they loaded.
- `space --table` creates its directory, and zero entropy is reported as 0, not -0.
- `project fused-gromov-wasserstein --help` described `--alpha` the wrong way round.
- Component spectra use the configured permutation strata; conflicting source cell IDs and invalid
  probability rows are rejected.
- `multimodal matrix-factor`, `multiresolution-factor`, `spatial-latent-factor` and
  `spatial-matrix-factor` reject a short `values` or `observed` row instead of panicking.
- Valid compartment partitions with thousands of interface segments are no longer rejected for
  rounding, and a fully enclosed compartment no longer fails its contact-fraction check.
- Compartment interface and outer-boundary lengths are correctly rounded; a last digit can change.
- Phylogenetic-spatial association counts relabelings that tie up to rounding, so p-values can rise,
  most for symmetric layouts.
- `cohort` nested-specimen stability ranks -0.0 and +0.0 as tied.
- `project categorical-*` and `project scalar-variogram` accept cell tables with unused
  `nucleus_area_um2` or `mark_probability` columns.
- Compartment fragmentation accepts valid results whose shares or entropies round past their limits,
  such as five equal islands.
- `pathology maps`, `pathology composition` and arbitrary-window IPP no longer refuse valid windows
  because of coordinate rounding.
- Every spatial `project` command reports store recovery, and mask errors print their
  `geometry error` prefix once.
- `simulate phase-field` output no longer ends with a newline.
- Functional permutation accepts axes that differ only in the sign of zero.
- Energy, max-T, functional and vector-semivariogram errors name the right analysis and limit.
- Level-set, reaction-diffusion and vascular simulations take one step, not none, when the duration
  underflows against the time step.
- Sparse-radius scattering no longer depends on node order in its zero-order mean and energy.
- Cached isotropic and translation cross-g results are checked against the request as strictly as
  border-corrected ones; cached probability-pair results with tiny probabilities are not refused.
- Inhomogeneous g records its cross-fit folds in the policy and configuration.
- CellViT bundle and NPY imports retry interrupted reads.
- Projected variogram results whose eigenvalue overflows the covariance check are refused.
- Ordinal site models simulate their prior for the prior predictive check, and PyMC replicated LGCP
  fits compute their finiteness and constraint diagnostics from the draws; both were placeholders.
- Replicated LGCP commands reject event totals and iteration counts that overflow.
- BYM and BYM2 accept a relative-risk interval whose lower end is exactly 0, and the Strauss worker
  accepts point IDs of 250 to 255 bytes.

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
- `sha2` is compiled optimized in debug builds; pull-request CI shards backend tests and
  calibration tests run weekly; workflow actions and lint tooling are pinned.
- Code is organized into domain crates with namespaced Rust APIs and one CLI command tree.
