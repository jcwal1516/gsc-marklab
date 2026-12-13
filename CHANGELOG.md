# Changelog

## Unreleased

### Scientific and serialized contracts

- Pre/post comparisons accept a declared patient. `marklab prepost`, `marklab multimodal
  prepost` and `marklab project marked-prepost` take an optional `--patient-id`, and a
  `multimodal batch` manifest takes an optional `patient_id` column on pre/post rows (an analyze
  row that sets it is rejected). The declaration states that both sections sample the same
  lesion of that patient, before and after treatment, and replaces the `case_id` match that
  decides `PrePostNotAnatomicallyComparable`; the `protein` match and the `pre`/`post` timepoint
  labels are still required. A declared comparison records the ID in the new optional
  `PrePostResult` field `declared_patient_id` and adds one sentence naming the declaration to a
  comparable interpretation. Without a declaration the result bytes are unchanged and the field
  is absent, so existing documents read as before; builds from before this change reject a
  document that carries the field. The durable comparison node's configuration digest covers the
  declared patient, so a declared comparison is cached apart from the undeclared one, whose key
  is unchanged. New library functions: `compare_marked_prepost_for_patient`,
  `compare_multimodal_prepost_for_patient` and `MarkedPrePostNode::with_declared_patient`.
  Constructing `PrePostResult` with a struct literal now needs the new field.
- Multiplex study recipes gain version 2, in which a slide can name a native cell table (CSV or
  Parquet, the `analyze` columns) and a GeoJSON mask instead of carrying its cells inline:
  `"cells": {"path": ..., "mask": ..., "columns": {<channel>: <native column>}}`. Inline and
  file-backed slides can be mixed. `columns` maps exactly the declared channels to native columns
  of their kind (`mark`; `mark_probability`, `tumor_probability`, `nucleus_area_um2`,
  `local_dab_od`, `local_hematoxylin_od`; `histologic_compartment`, `slide_region`, `block_id`,
  `stain_batch`). Rows are kept by the same mask and quality rule as `analyze`; cell IDs become
  `"{length}:{slide_id}:{cell_id}"` as the Python client writes them, kept rows are sorted by that
  ID, and a repeated `cell_id` or a table carrying more than one `slide_id` is rejected. Kept cells
  count toward the recipe's per-slide, total and memory limits as they are read; a table may be
  at most 1 GiB and a mask 16 MiB. A file-backed slide's durable identity is a new kind,
  `application/vnd.marklab.multiplex-slide+json;version=2`, covering the slide JSON and the
  contents of the table and mask, so editing either file reruns that slide. `marklab space`
  reads version 2 recipes through the same adapter and resolves the two paths relative to the
  recipe file. `marklab study run` resolves them the same way, through the new library function
  `marklab::pathology::execute_multiplex_study_file`, which takes the recipe's path alongside its
  bytes; `execute_multiplex_study`, which takes only bytes, still needs absolute paths. Version 1
  recipes are read exactly as before, with the same outputs and cache keys; the only changed
  text is the unsupported-version message, which now says `version 1 or 2`.
- `marklab study describe` reports `"version": 2` and `"accepted_versions": [1, 2]`, describes
  inline and file-backed slides under `"slides"`, and lists the 1 GiB cell-table and 16 MiB mask
  limits. Its other keys are unchanged.
- `analyze`, and every command or `PatternLoader` call that reads a cell table through the same
  loader (classical, nearest-space and the project spatial commands), rejects a table whose rows
  carry two different `slide_id` values, naming the row and both IDs. Such a table was merged
  under the first row's `slide_id` before. Rows without a `slide_id` are still accepted.
- The patch-overlap table writers charge memory for the table's real layout: six Arrow body
  buffers, not seven, and two Parquet leaf columns of footer metadata, not three. The Arrow IPC
  writer's per-batch charge drops by 63 bytes and its retained charge by up to 126 bytes; the
  Parquet writer's retained charge drops by 3,288 bytes per row group on 64-bit targets. An
  overlap write that missed its budget by less than that now succeeds. Written bytes, digests
  and reader budgets are unchanged.
- Rerunning a project command after marklab has been rebuilt recomputes the result and records
  it beside the earlier one, instead of stopping with `durable cache key … conflicts with
  recorded execution identity`; a later rerun with the same build replays it. Durable cache keys
  now bind the running build (version, commit, compiler, features and the content of the
  executable), so every existing project recomputes each step once on its first run after
  upgrading, and a paused multiplex study resumed under a different build recomputes its
  finished slides. Earlier ledger records stay and count toward the ledger's 10,000-record and
  16 MiB limits. Keys of in-memory (non-durable) runs are unchanged. `project classical` and
  `project nearest-space`, which already bound the build, record a new `cache_key` value in
  `result.json` and `run_manifest.json`; no scientific value or output digest changes.
- Every `marklab` command reports a failure as `Error: <message>`, for example
  `Error: configuration error: ...`, instead of the Rust debug form (`Error: Config("...")`).
  Multi-line messages print as lines and quotes are no longer escaped. Exit codes are unchanged:
  1 for a failed command, 2 for a usage error.
- Marked-analysis and marked pre/post project nodes label their stored result
  `application/vnd.marklab.result+json;version=0.5`, matching the format 0.5 document they have
  stored since that format was introduced; the label still said 0.4. The marked-analysis adapter
  revisions move to `marked-analysis-v7` and `declared-marked-analysis-v7`, so a project saved
  earlier recomputes those nodes once under new cache keys and keeps its old ledger entries.
- `marklab::cli` exports `native_runtime_provenance`, which identifies the running build for
  durable project provenance, and `report_recovery`, which prints the one-line project recovery
  notice. The `marklab` binary calls these instead of carrying its own copies. Its error for an
  executable larger than 4 GiB now reads `Marklab executable exceeds the four-GiB provenance
  hashing limit` instead of `input exceeds its provenance hashing limit`.
- `marklab_core::backend::BackendContract::new` (also `marklab_bayes::BackendContract::new`)
  builds a backend contract from a name, a version and the two asset digests, and pins this
  release's Python version. Every worker request in the workspace now builds its contract through
  it; the fields stay public and the serialized contract is unchanged.
- `marklab_bayes::protocol::conditional_multitype_mark_sensitivity::Scenario::scenario` is a
  `String` instead of a `&'static str`, so `bayes conditional-multitype-mark-sensitivity` builds
  its five scenarios with the shared prior-scale builder. Scenario names, order and scales in the
  result are unchanged.
- A configuration file that cannot be parsed at all is reported as
  `configuration error: TOML parse error ...`, without the meaningless `.: ` prefix. An error in a
  named field still names it.
- SHA-256 text is checked the same way everywhere: exactly 64 lowercase hexadecimal characters.
  An uppercase digest is now rejected in the edge-corrected spatial and pair-correlation result
  documents, in `--embedding-projection-identity` and in the SAR, BYM and BYM2 weights identity,
  each with its existing message. Stored graph and node results that checked only the length of a
  digest now reject non-hexadecimal text as well. Marklab writes lowercase digests, so its own
  output is unaffected.
- `marklab space` with a `multiplex_study_recipe` source checks every slide as `marklab study`
  does and rejects, with the study's message, a recipe the study rejects at slide level:
  cell IDs that are not increasing within a slide or repeat across slides, a slide without
  exactly the declared channels, an invalid channel declaration (measurement status,
  provenance, unit, mark ID, binary value outside zero/one, oversized categorical level), an
  invalid patient ID, one patient in two groups, a mismatched observation column, or a window
  above the study's limits. SPACE accepted these before. Six rejections SPACE already made
  (repeated specimen IDs, an invalid class code, mismatched coordinate rows, no slides, a channel
  declared twice, a repeated cell ID) now carry the study's message, prefixed `multiplex study:`;
  the no-slides rejection is now a configuration error. The recipe's design, including its two
  group names, and its `limits` are still not applied by SPACE. Results are unchanged for every
  recipe both commands accept, and `marklab study` output and cache keys are unchanged. Both
  commands now build one internal slide record from a recipe slide.
- `project test-cell-patch-complementarity` reports request rejections with the same text
  as the direct command: the `invalid Bayesian specification: ` prefix is gone from the
  dimension, fold, alpha-grid, timeout, ridge-alpha and `patient_id` messages. The exit status is
  unchanged. Seven project commands (SMC-ABC growth front, patient nested fields, cell-patch
  complementarity, cohort equivalence and noninferiority, Max-T calibration, projected embedding
  variograms) now read, validate and build their request through the same function as their
  direct command; their outputs, help text and cache keys are unchanged.
- Every standardizing fit uses one rule for a feature that does not vary: a feature is inactive
  in a fit when `max|x − c| ≤ 1e-12 × max|x|` over the fitting rows, a rule relative to the
  feature's own magnitude and so independent of its unit. An inactive feature standardizes to
  exactly zero for training and held-out rows, is left out of estimation, and reports zero
  loadings or weights. Results list such features under `inactive_features`, a key that is
  present only when the list is non-empty, so results without inactive features keep their
  bytes. This replaces four different behaviours (zeroing, leaving the scale at 1, scaling
  rounding noise to unit variance, and rejecting the input) across kernel fusion, the logistic
  classifier, region retrieval, cell-patch complementarity, mixture-of-experts fusion, joint
  embedding, regional assay and the multimodal factor-model workers. When no feature is active,
  supervised predictors evaluated over folds fit their intercept-only model, as kernel fusion
  already did; region retrieval, mixture-of-experts and the factor models still reject the fit.
  Numbers change only for inputs that contain an inactive feature: kernel-fusion RBF
  predictions no longer depend on constant columns, and near-constant columns no longer enter
  kernels, coefficients or distances at full weight. The logistic classifier follows the rule
  but does not list inactive features, because its saved model format is unchanged.

- Worker requests and results bind a worker source digest that covers the worker script, its
  sibling worker scripts and the `marklab_worker_support` package, where they used to bind the
  worker script alone. Editing shared worker code now invalidates saved project results instead
  of reusing stale ones; existing saved Python-backed results are recomputed once.

- `pathology regional-assay` binds its worker to the pinned backend like other worker commands.
  Results gain `backend` and `request_sha256`, which the CLI checks before writing.

- Worker timeouts and failures name the backend actually running (for example SimpleITK, JAX or
  SciPy) instead of always "GUDHI worker".

- Every identifier is checked by one rule, in Rust and in the Python workers: nonempty, at most
  255 UTF-8 bytes, no surrounding whitespace, no control characters. Padded or over-long
  identifiers that some inputs used to accept, strip or truncate are rejected with a message
  stating the rule. A shared fixture is tested against both implementations. Study-object IDs
  in the Bayes models that were capped at 128 bytes now accept 255, and so do the names that
  become model labels (ordinal levels, negative-binomial units and predictor names, prior names,
  the PSIS-LOO model, target and held-out unit, replicated conditional-mark groups and types).

- The Bayes, transport, causal, policy, longitudinal, simulation and SBI crates apply that
  identifier rule to every ID and name they read. Values that passed when merely non-blank
  (causal unit, cluster, scenario, matched-set and candidate IDs; policy backend, mode and
  method IDs; phylogenetic clone, node, patient and specimen IDs; out-of-distribution domains)
  now follow the full rule. Sparse CAR region IDs and coordinate frames allow 255 bytes instead
  of 256. Interference and exposure graph edges, cluster assignments and phylogenetic tree edges
  reject a padded name instead of trimming it to find a match.

- Cell tables (CSV or Parquet) reject padded or invalid slide, section, stain-batch, block,
  region and compartment values instead of trimming them. `classifier fit` rejects padded
  label-table IDs, labels, subset values and groups. `marklab batch` and `multimodal batch`
  reject padded manifest IDs. Mapper, kriging, nematic, mutual-information and
  partial-information names, IPP event and node IDs, neighborhood label pairs and feature-table
  modality and unit follow the identifier rule. Categorical source and target levels accept 255
  bytes instead of 128.

- `multimodal batch` reads its manifest within 16 MiB, checks every row before running any, and
  rejects a repeated ID. `multimodal analyze` reads landmarks within 1 GiB and rejects H&E, IHC
  and CellViT tables that repeat a `cell_id`, naming the ID and both rows. Ordinary kriging
  rejects repeated target IDs.

- The command-line checks in front of those libraries state the same identifier rule: feature
  names, tensor mode names, neural mark labels, atlas domains, cohort endpoint, feature, family
  and nuisance names, group labels, and persistence and embedding strata. Padded cohort Max-T
  and MMD endpoint and feature names and padded persistence groups and strata, which were
  accepted, are rejected. Multisite-covariate nuisance names accept 255 bytes instead of 128.

- `multimodal hierarchical-factor` rejects an entity whose `parent_id` names no entity in the
  input, naming both. MOFA and dropout-robust reject more than 10,000 rows, as the sibling
  multimodal models already did. The identity of the Python support package recorded by
  durable project runs covers `.py` files in subpackages, matching the worker source digest;
  it is unchanged for the current flat package.

- `classifier fit` lists `inactive_features` in the saved model and in the fit report when a
  feature column does not vary for any ensemble member. The key is absent otherwise, and those
  files are byte-identical to before. A model that carries the key cannot be read by an older
  binary. `classifier predict` rejects a model whose `inactive_features` names an unknown or
  repeated column, or a column with a nonzero coefficient, and an inactive feature contributes
  exactly nothing whatever value is supplied.

- Cell-patch complementarity, direct and project, treats a per-patient difference in held-out
  absolute error of at most 1e-12 x S as an exact tie, where S is the mean held-out absolute
  error of the intercept-only model. When every difference is a tie the statistic and effect
  are 0 and the p-value is 1. Before, a comparison of two models that both fit exactly returned
  a p-value decided by rounding noise, and two identical predictors failed. Comparisons with
  real differences are bit-identical. A stored project run that contains such a degenerate
  comparison no longer replays bit-exactly.

- SAR and BYM predictor names and the PSIS-LOO worker's `heldout_unit` follow the identifier
  rule.

- The paired sign-flip test, paired Max-T and the repeated-measures Freedman-Lane test no longer
  fail when a sign-flip replicate has zero spread (for example differences `[d, -d]` flipped to
  `[d, d]`). Such a replicate counts as infinitely extreme in the direction of its mean, or as 0
  when its mean is 0. Results that succeeded before are bit-identical, and the error for
  observed data with zero spread is unchanged. Paired Max-T reports that the critical value is
  infinite when too few pairs leave no finite one.

- The repeated-measures test rejects more than 1,000,000 rows, the cap its sibling cohort
  tests already apply.

- `marklab batch` rejects a manifest in which two rows share an ID, naming the ID and both rows,
  before it runs any row; before, the earlier rows ran and the repeat failed late on its output
  directory. CSV and Parquet cell tables reject a `case_id`, `timepoint` or `protein` that is
  empty, padded, over 255 bytes or contains control characters. The multimodal library API
  rejects a padded H&E `cell_type` instead of trimming it.

- `project scalar-variogram` stops loading cells once the kept cells exceed
  `--memory-budget-mib`, as the other project commands do, instead of reading up to the fixed
  1 GiB table cap.

- `project cohort-max-t`, `cohort-mmd` and `cohort-energy` report input faults in the direct
  commands' words, naming the patient and the fault, and report a non-UTF-8 CSV header with a
  readable message instead of a debug dump. `project cohort-cluster-covariate-permutation`
  drops an extra "cohort input error:" prefix.

- The cohort, graph and embedding analyses apply that identifier rule to every ID and name they
  read: patients, specimens, sites, clusters, groups, conditions, blocks, endpoints, features,
  covariates, nodes, strata, bins, types and relations. Control characters and over-long values,
  which many of these checks accepted, are rejected. Endpoint and feature names in Max-T, paired
  Max-T, MMD and calibration no longer accept surrounding whitespace. Caps move from 128 to 255
  bytes for covariate and nuisance names, and from 256 to 255 for exchangeability patient and
  block labels, motif tokens and source cell IDs. In the cohort library a declared but empty
  patient block is rejected instead of being read as no block.

- Duplicate-position checks treat -0.0 and +0.0 as the same coordinate on every axis, so
  `(0, y)` and `(-0, y)` are rejected as duplicates in local multivariate Moran, conditional
  multitype mark, 3-D point, landmark registration, spatial latent factor and GP, NNGP and
  predictive-process inputs.

- `multimodal matrix-factor`, `multiresolution-factor`, `spatial-latent-factor` and
  `spatial-matrix-factor` report a row whose `values` or `observed` array is shorter than the
  feature list as a validation error instead of panicking.

- Input files must be regular files: a directory or FIFO is rejected instead of blocking or
  failing obscurely. Configuration, manifests, result documents and masks are capped at 16 MiB,
  and cell tables read without a memory budget at 1 GiB. A file that grows past its limit while
  being read is reported as too large instead of being truncated. `analyze`, `classical`,
  `nearest-space` and the spatial, piecewise-compartment and categorical project commands stop
  reading a cell table as soon as the cells kept exceed the memory budget. The binary reads
  every Bayes, cohort and study input through the same bounded reader, so the roughly forty
  inputs that had no regular-file check or no size cap now have both.

- Commands never overwrite an existing output. The simulation commands, `profile`,
  `inspect-slide`, `smoke`, the graph commands, the SPACE tables and the `analyze` timing and
  trace files now fail with "output already exists: <path>" and publish each file complete or
  not at all, as every other command already did. `analyze` checks its timing and trace
  destinations before doing any work. `extract-region` publishes its PNG the same way and,
  with `--force`, replaces an existing file through a staging file.

- Cohort commands state the 512 MiB input limit they enforce; several messages said 16 MiB.

- Add `pathology regional-assay` for registered capture membership, gated summaries, reference geometry, patient-held-out regional evaluation and frozen H&E-only scoring.

- Add `bayes fit-uncertain-multitype-mark`: coherent class-probability fields feed label
  realizations, rebuilt neighborhood counts and Laplace conditional mark fits. Results retain
  within-fit and classification variance, Gaussian-mixture intervals, label-sampling error,
  soft composition/pair summaries and a hard-label baseline. This is a bounded forward
  approximation with fixed locations and a Research claim, not a joint location/classifier
  model. Existing Bayesian model contracts are unchanged.

- Add `multimodal joint-embedding fit`, `transform`, and `evaluate` for arbitrary paired numeric
  views. Group-balanced linear VICReg projections can be saved and applied with exact feature-schema
  checks. Nested group evaluation refits representations within training folds and compares seven
  predictors, including original features and linear kernel fusion. New standalone version-one JSON
  artifacts use the existing pinned CPU worker and exclusive output writer. Evidence remains Research;
  no existing result format or probabilistic workflow changes.

- `spectrum preprocess` can bin by area: with `"aggregate": "area"` in `binning`, each bin is the
  integral over the bin of the straight lines joining consecutive points, the curve
  `total_ion_current` integrates, instead of the sum of the bin's points. A summed bin grows with
  the number of points in it, so spectra from instruments that sample m/z at different spacings
  give summed bins on different scales even after `total_ion_current`; area bins do not. `"sum"`
  stays the default, and summed results and feature-table provenance are written exactly as
  before. Area results record `"aggregate": "area"` in `binned` and in the feature-table
  `binning` provenance, so a model fitted on one kind of bins refuses tables of the other and
  `spectrum feature-table` refuses a directory that mixes them. `marklab-spectrum` adds
  `BinAggregate` and an `aggregate` field to `BinSpec` and `BinnedSpectrum`; struct literals of
  either must set it.

- Blocked `cohort covariate-permutation` and `cohort covariate-matrix-permutation` now remove block means
  before the residual permutation, which puts block fixed effects in the model. Before, residuals moved only
  within blocks but the model had no block terms. The p-value then tested the within-block contrast, while the
  reported effect, standard error and statistic were not adjusted for block, so they disagreed whenever the
  groups differed by block. Both documents are now version 2 and report `block_indicator_columns`.
  `reduced_model_columns`, `full_model_columns` and the residual degrees of freedom count the block columns. A
  blocked run needs at least one block that contains both groups. Unblocked results are unchanged.

- Result format 0.5 adds `xi_resolution` to spectrum and component summaries: whether the
  shell that sets `xi_um` lies inside the eligible range or at its lowest- or highest-`k`
  edge, and the wavelengths of its eligible neighbours. At the lowest-`k` edge the window
  may hide a longer correlation length; `report.md` says so.

- Preserve configured permutation strata when computing component spectra, including the
  unavailable result for a component with no exchangeable labels. Reject conflicting source
  cell IDs at the declared-input boundary and invalid probability rows at the direct analysis
  boundary.

- Retain `g = 0` and cross-type `g = 0` when kernel support is empty but the estimator's
  normalization is positive, for border, isotropic, translation and intensity-reweighted
  estimators. Zero estimates participate in inference. Existing result formats and legacy
  unavailable-zero documents remain readable; affected workflow revisions invalidate old caches.

- Add `numerics hyperuniformity` (`marklab.hyperuniformity` version 1): the scattering
  intensity of cells at the allowed wavevectors of a fully observed rectangle, binned means,
  the extrapolated `Ŝ(0)`, the `H` index and a power-law exponent `α`. Five public CODEX
  squares agree with structure-factor 2.2.1.

- Add `numerics landy-szalay` (`marklab.landy_szalay` version 1): the Landy–Szalay two-point
  correlation of cells against a caller-declared random catalog inside the tissue window,
  with raw DD, DR and RR counts. Counts on 15 public CODEX patterns are identical to TreeCorr
  5.1.4.

- Add `numerics mapper-graph` (`marklab.mapper_graph` version 1): the Mapper graph of cell
  feature vectors over a one-dimensional lens with a declared interval cover, single-linkage
  threshold and minimum shared cells. Twelve graphs on public CODEX cells are identical to
  KeplerMapper 2.1.0.

- Add `numerics mutual-information` (`marklab.mutual_information` version 1): the
  Kraskov–Stögbauer–Grassberger estimate between two cell marks, unclipped, with a seeded
  variogram-matching surrogate null or a block permutation null. Estimates agree with
  scikit-learn 1.9.1 in 59 of 60 public cases; one differs by 1.07e-5 through scikit-learn's
  tie-breaking noise. The variogram-matching null held size under autocorrelated fields where
  ordinary permutation rejected up to 89% of the time.

- Add `numerics lacunarity-fractal-dimension` (`marklab.lacunarity_fractal_dimension`
  version 1): box-counting dimension with its regression fit, and gliding-box lacunarity, for
  a declared binary mask, pixel size and box sizes. It agrees with
  `lacunaritycovariance::gblemp` 1.1-9 and an independent R box count on 40 public CODEX cell
  masks.

- Add `numerics bond-orientational-order` (`marklab.bond_orientational_order` version 1):
  per-cell k-atic order `ψ_k` with nearest-count or radius neighbors and a border rule. It
  matches double-precision evaluation on freud 3.6.1's neighbor lists within 2.2e-16; freud's
  own single-precision values differ by up to 7.0e-4, beyond the prespecified bound.

- Add `numerics ordinary-kriging` (`marklab.ordinary_kriging` version 1): ordinary kriging
  with a declared exponential, spherical or Gaussian variogram, a declared neighbor search and
  leave-one-block-out held-out checks (RMSE, standardized errors, 95% coverage). It agrees
  with SciKit-GStat 1.0.23 on 600 public CODEX cells.

- Add `numerics morisita-dispersion` (`marklab.morisita_dispersion` version 1): Morisita's
  index, the Smith-Gill standardized index and the Poisson-quadrat chi-square test on whole
  quadrats of a declared grid inside the tissue window. It agrees with
  `vegan::dispindmorisita` 2.7-6 on 30 public CODEX cell patterns.

- Add an optional `support_rule` (`expected_pair_count`) to `pathology spatial-study`
  designs, declared before analysis from counts and border distances. With it, `g` and
  cross-type `g` bins with eligible centers but no pairs are estimates of zero, and null
  simulations lacking eligible centers where the observed pattern has them are redrawn
  under a bounded conditional Monte Carlo test; slides failing the rule stay unavailable
  with the radius named. Designs without the rule give unchanged results. The calibration
  scenarios `sparse_cross_g_refit` and `cluster_g_refit` now supply size (0.046 among 693
  available of 1,000) and power (250/250) evidence instead of support-handling checks.

- Add an SPDE prior for the `multimodal spatial-latent-factor` factor (`latent_field.kind =
  "spde_alpha_two"`, smoothness 1): a mesh-based Lindgren–Rue–Lindström precision with
  barycentric projection to the regions. Requests without the option are byte-identical.
  Move the finite-element assembly, rectangular mesh, projection and one-factor MAP fit into
  the shared `marklab_worker_support.fem` module used by the `bayes` SPDE commands; their
  results are unchanged and their worker digest changes. The `multimodal validate`
  `spde_factor_recovery` entry now runs a recovery comparison against the dense Matérn-3/2 GP
  instead of reporting `blocked_missing_mesh_owner`.

- Add `bayes unbalanced-fused-gromov-wasserstein`: fused unbalanced Gromov–Wasserstein with
  KL-relaxed marginals through pinned POT 0.9.7.post1 (`marklab.unbalanced_fused_gromov_wasserstein`
  version 1), with three starting plans, recomputed objective terms and analytic and
  independent-optimizer known answers. The partial FGW output's `unbalanced_fgw_status`
  now reads `available_as_bayes_unbalanced_fused_gromov_wasserstein` instead of
  `blocked_no_pinned_fgw_backend_with_kl_relaxed_marginals`.

- Export each slide's observed and simulated within-slide null curves from
  `pathology spatial-study` as `null-curves.json` (format
  `marklab.pathology_spatial_null_curves` version 1), on the reported scale and masked to
  the radii the ERL envelope used. `result.json` is unchanged. GET 1.0-9 reproduces the
  exported curves' ERL p-values and bounds on six public retinal cases and one synthetic
  inhomogeneous Poisson case.

- Replace the `bayes advanced-cluster` k-means heuristic with a Bayesian Thomas cluster
  process: parents on a declared dilation of each rectangular window sampled by spatial
  birth–death MCMC, lognormal pooling of `κ`, `μ` and `σ` across patients, ArviZ R-hat and
  ESS over several chains, an exact edge-truncation share, posterior predictive checks and
  work and memory bounds checked before sampling. Non-converged fits are published as such.
  Add `bayes advanced-cluster-sbc`. The output is `marklab.bayesian_thomas_cluster_model`
  version 1; version-2 heuristic outputs are no longer produced but remain readable through
  `ClusterModelDocument`. Legacy heuristic inputs are rejected; the finite binary Gibbs
  exchange fit is kept as an optional, independent `finite_gibbs` input.

- Remove CellViT assumptions from the shared cell-embedding storage path. Version-2
  provenance declares the producer's dimension, pooling, normalization, input channels,
  modality and stain; verified sources use generic CSV/NPY labels. The original version-1
  CellViT reader and canonical bytes remain supported.
- Add bounded model-independent float32 NPY readers and `bayes vector-semivariogram
  --vectors`. Separate-NPY runs use result version 2 to bind both coordinate and vector
  sources; existing CSV-only results and the main result reader are unchanged.
- Compute the unweighted sample-covariance correction directly as `(n - 1)/n`
  while retaining scaled compensated cross products. The exact three-row oracle's
  first diagonal changes from `0.9999999999999999` to `1.0`; effective sample size
  is exactly `n`. Caller-weighted calculations and serialized field meanings are unchanged.
- Make adaptive SPDE optimization satisfy its existing gradient requirement even when
  SciPy reports a successful objective-change stop. The holed-window regression's gradient
  changes from 3.30e-4 (rejected) to 3.62e-5 (accepted), within the same 1,000-iteration
  budget and unchanged 2e-4 limit. The objective and serialized field meanings are unchanged.
- Correct rectangular translation-overlap arithmetic. The previous polygon-clipping
  path introduced avoidable error even for exact axis-aligned rectangles; the bounded
  rectangular formula now agrees with independent pair sums and spatstat. On a public
  beta-cell regression, K(18.75 µm) changes from 169.17194815987222 to
  169.1719483393978 µm². Translation cache identities are advanced so old values are
  not replayed. Nonrectangular geometry still uses the existing polygon path.
- Preserve correctly rounded floating-point values when reading JSON results and
  cache inputs. Decimal values such as `57.925000000000004` must reopen as that same
  binary64 value. Existing strict result validation and the main result reader remain.
  Durable source-node cache identities include the JSON number-parsing policy, so a
  result cached under the previous parser is recomputed once instead of replayed.
- Add the explicit `binary_symmetric_including_isolates` Moran/Geary policy. It retains
  isolated observed cells in the mean, variance and permutation population. Existing
  binary and row-standardized policies remain strict; zero-edge graphs are unavailable.
- Add directed categorical cross-L curves and transformed ERL bounds to cross-K results.
  The expanded standalone contract is `marklab.categorical-pair/2`, with a new durable
  artifact schema. Cross-K and mark-connection definitions are unchanged.
- The main result document is format 0.5. Its reader accepts 0.5; it does not convert
  0.2, 0.3 or 0.4. See [the format notes](docs/result-format-0.5.md) for changes introduced
  in this development batch, including typed metadata, permutation-count fields and
  `xi_resolution`.

### Public-data validation and interoperability

- Add `marklab spectrum preprocess` and the `marklab-spectrum` crate: read one Bruker flex
  MALDI-TOF acquisition (`fid` with `acqu` or `acqus`), convert time of flight to m/z, apply
  declared steps in order (square root, Savitzky–Golay, SNIP baseline, total ion current, trim)
  and optionally sum fixed-edge m/z bins. High-precision calibration, LIFT, PSD and V1.0 CTOF2
  calibrations are rejected rather than approximated. On readBrukerFlexData 1.9.3's two example
  spectra, raw intensities match readBrukerFlexData exactly and m/z within 2.0e-12 (its root
  formula cancels; Marklab's does not), every step matches MALDIquant 1.22.3 within 2.8e-12 of
  the spectrum maximum, the 6,000-bin vectors agree with a per-bin R sum within 2.8e-12, and the
  HPC example is rejected. `--text` reads two-column spectra such as DRIAMS `raw` files.

- Add `marklab spectrum feature-table`, `marklab classifier fit` and `classifier predict`. A
  feature table is a Parquet file with an `id` column, numeric feature columns and
  `marklab.feature_table` metadata (modality, unit, provenance); `spectrum feature-table` writes one
  from binned spectra, and other modalities can write it from Python (checked with pyarrow, pandas
  and polars). `classifier fit` fits an ensemble of L2-penalised logistic regressions predicting a
  binary label (one per inner fold, scikit-learn-equivalent within 1e-7), Platt-calibrates it on
  held-out margins and calibrates class-conditional cross-conformal calls; outer cross-validation of
  that whole procedure reports AUROC, average precision, Brier score, reliability and
  false-negative, false-positive and abstention rates. `classifier predict` applies the saved model
  and refuses tables made differently.

- Compare `numerics categorical-enrichment` with imcRtools 1.16.0 `testInteractions`
  (classic) and SPIAT 1.12.1 `mixing_score_summary` on three public CODEX spots. Graphs and
  per-cell neighbor statistics agree (≤3.6e-15), permutation p-values agree within 0.0158,
  and SPIAT's interaction counts and mixing scores are reproduced exactly.

- Add `upstream_formats.mcmicro_csv_slide` to the Python client: one MCMICRO (MCQuant)
  quantification CSV with explicit micrometre scales and window. On nf-core's public tonsil
  CyCIF test output it reproduces the table exactly, and the table's centroids and areas match
  the segmentation mask. The Steinbock reader now shares the same bounded CSV reader; its
  messages are unchanged.

- Calibrate the shipped `analyze` primary endpoint and the `multimodal` enrichment by shuffle
  experiments across layouts, prevalences and all four multimodal null models, with size
  and power criteria fixed in advance and a weekly scheduled run. The earlier control
  reused one permutation seed, so it measured a single reference set rather than the test.
  The experiment also shows that one clone covering a quarter of a small window is
  rarely detected by the low-k primary endpoint.
- Add bounded categorical co-occurrence curves with public Squidpy agreement on
  1,107 CODEX cells at four physical radii, preserving exact class-pair counts.
- Add categorical neighborhood enrichment with exact fixed-count graph-null moments
  and separate deterministic Monte Carlo estimates. Public counts agree with Squidpy;
  exact moments agree with the same formulas evaluated separately in rational arithmetic,
  and a whole-slide regression checks them against the textbook Cliff–Ord form. The
  exact calculation uses 256-bit intermediates; it previously overflowed from about
  60,000 cells. Simulation z-score parity is unassessed.
- Add group degree, closeness and average clustering on physical-radius graphs, with
  public Squidpy/NetworkX agreement and explicit disconnected-graph conventions.
- Validate patient-level two-group Max-T on the Schürch colorectal CODEX cohort
  (35 patients) and curated Jackson breast-cancer IMC cohort (100 patients), with
  independent SciPy/NumPy calculations. Deterministic quantities use fixed limits;
  adjusted p-values use a Monte Carlo error limit that replaced a fixed 0.03 after review.
- Exercise the CSV-to-multiplex workflow on 138,567 Schürch cells in 70 fields. Preserve
  and document the preceding resource-limit and isolated-cell support failures.
- Add explicit calibrated cell-table import to the Python client, preserving source cell
  IDs, channel declarations, missingness and patient membership.
- Check native CSV/Parquet and derived sparse AnnData interchange on observed Schürch
  cells, Steinbock paired tables on its upstream mock dataset, and public Aperio JPEG2000
  pixels against OpenSlide. Each profile has explicit limits; these do not imply universal
  compatibility with every upstream export or image codec.
- Import classified single-ring QuPath nucleus annotations with explicit calibration,
  using a public PUMA melanoma ROI to check identities, classifications and centroids.
  Reject duplicate JSON fields and unsupported geometry/object profiles.
- Check 128 published STHELAR CellViT-SAM-H vectors through native NPY, Arrow IPC and
  Parquet file paths, preserving all 163,840 values exactly. The codec test uses explicitly
  synthetic provenance; the source does not supply a verified checkpoint identity for the
  strict normalized CellViT bundle.
- Compare rectangular homogeneous K/L and g with spatstat on public retinal patterns,
  and compare directed cross-g with independent pair sums. Exact equality with the
  package's discretized cross-g curves fails the fixed tolerance and remains documented.
- Check public reduced-sample F/G curves and their finite J ratio against spatstat with
  explicit probe and border conventions. Exact agreement applies to the demonstrated
  rectangular observed curves; it does not calibrate their inferential extensions.
- Validate the unweighted observed vector variogram against SciKit-GStat on 1,107
  Schürch cells. Weighted and inferential variants retain separate Research scope.
- Pin the R/spatstat/GET reference environment and configure the scheduled calibration
  workflow to run it; that job has not yet run in CI. Add directed public-data cross-K/L comparisons, default-package comparisons,
  and an explicit fixed-count leave-one-out intensity derivation.
- Replace age-based maturity labels with an evidence ladder. Promote only demonstrated
  configurations; distinguish unsupported-input tests from size and power calibration.
  Mark unimplemented methods as Planned rather than out of scope, and document the
  Research-tier command families in `docs/research-workflows.md`.

### Engineering in the unreleased development batch

- Build the root package's integration tests as 29 binaries instead of 497. Test files moved,
  names unchanged, into `tests/<group>/` behind one `main.rs` per group, so a former
  `--test graph_heat_cli` is now `--test graph graph_heat_cli::`. Fifteen files that need their
  own process or are named by CI stay standalone. The `pr` and `calibration` nextest profiles now
  select by test-name prefix and choose the same tests as before. A clean all-features test build
  went from 30 to 20 minutes and its `target/debug` from 11 GB to 7.7 GB. A workspace contract test
  fails if a file in a group directory is not declared in its `main.rs`.
- Debug and test builds compile `sha2` optimised. A durable project command hashes the whole
  executable, which dominated its run time in a debug build: `project classical` on a four-cell
  fixture went from about 7 s to about 0.6 s. Release builds and all outputs are unchanged.
- Update Arrow and Parquet from 56 to 60. Parquet 60 keeps its Thrift footer types private, so
  the bounded Parquet preflight carries parquet 56.2.1's generated types (Apache License 2.0) with
  a local generic serialization trait and the IEEE 754 column order added. Newly written embedding
  tables differ from earlier ones in two ways that no writer option restores: Parquet files record
  IEEE 754 total order instead of the type-defined order for the float embedding column (one byte),
  and Arrow IPC files carry an empty validity buffer instead of an all-valid bitmap for each column
  without nulls, so they are smaller. Content digests of new tables therefore change. Preflight
  and readers accept both forms, so tables written with Arrow and Parquet 56 remain readable, and
  decoded-byte budgets still count every validity bitmap, so they are the same for both. The
  row-link Arrow writer no longer patches its validity bitmap. Parquet 60 also moves Parquet off
  `zstd` 0.13.
- Update `wsi-rs` from 0.5.0 to 0.9.0 and the transitive `libz-sys` from 1.1.29 to 1.1.31, which
  resolves RUSTSEC-2026-0391, -0398, -0403 and -0418. `wsi-rs` 0.9 reads `zstd` 0.14.3 and `j2k`
  0.13.1 and no longer depends on `czi-rs`, so `zstd` 0.13 and `zstd-safe` 7 leave the graph. No
  marklab source changed. The public Aperio JPEG 2000 region now decodes identically to OpenSlide
  (maximum and mean absolute RGBA difference 0, from 24 and 2.41 with 0.5.0).
- Raise the limit on hashing the marklab executable for project provenance from 1 GiB to 4 GiB.
  With `wsi-rs` 0.9 a Linux debug build with all features and full debug info is larger than
  1 GiB, so a native study run from it stopped with "input exceeds its provenance hashing limit".
  Hashing streams the file, so memory use is unchanged.
- Name the spectrum and classifier commands for what they do rather than for MALDI-TOF
  susceptibility: `microbio preprocess` and `microbio feature-table` are now `spectrum preprocess`
  and `spectrum feature-table`, which takes `--modality` and `--unit`; `microbio fit-ast` and
  `predict-ast` are now `classifier fit` and `classifier predict`. Their configuration names a
  `label_column`, `positive` and `negative` label values and an optional `subset` instead of an
  antibiotic, resistant and susceptible categories and a species, and their reports give
  false-negative and false-positive rates instead of very major and major errors. A feature table's
  unit may be any name. Models are `marklab.classifier` files; `marklab.ast-model` files must be
  refitted. [Pipelines](examples/README.md) maps the susceptibility terms and shows the command
  sequences. The library crate `marklab-microbio` is now `marklab-spectrum`, and its
  `MicrobioError` is `SpectrumError`.
- The `cohort` commands read input tables of up to 512 MiB, raised from 16 MiB, so tests over
  thousands of endpoints or features fit. Each command's work limits are unchanged; `cohort
  max-t`, for example, still allows at most 10^8 patient-endpoint-permutation evaluations. A
  table is read whole: a 216 MB `max-t` table of 100,000 patients and 60 endpoints peaked at
  0.70 GB resident memory in a debug build. `cohort max-t-calibration` and the `project
  cohort-*` commands keep their own input limits.
- Pull-request CI runs the backend tests in six parallel shards and leaves out the Bayesian
  calibration, prior-sensitivity and PyMC/NumPyro agreement tests (nextest profiles `pr` and
  `calibration` in `.config/nextest.toml`). Those run weekly in the Backend calibration
  workflow. The backend job had taken about three hours on two test threads.
- Organize scientific implementations and worker contracts into domain crates, expose
  namespaced Rust APIs, and parse CLI commands through a shared typed command tree.
- Consolidate durable project nodes, input validation, worker execution, timeout bounds,
  finite-result metadata and columnar artifact handling.
- Keep failed Bayesian diagnostics visible, use each quantity's Monte Carlo error in
  cross-backend comparisons, and pin workflow actions and Python lint tooling.
- Strengthen Linux-sensitive PyMC tests. Local macOS evidence does not verify Linux;
  Docker is unavailable on the development host and the branch still needs CI after push.
- Add this changelog and software citation metadata. No release, tag or publication has
  been created by these changes.
