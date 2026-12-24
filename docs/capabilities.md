# Command index

## Evidence tiers

Research requires synthetic known answers and explicit assumptions. Experimental adds
independent or analytic agreement and real public data. No command meets Core criteria
(calibration across shapes/prevalences, a patient cohort and stable output).
Caller-supplied `marklab policy` labels (`experimental`, `research_only`, `established`, `validated`) are separate.

## Command maturity

Use `marklab <command> --help`. Default tier is Research. `project` inherits the
method's tier. `smoke`, `backend doctor`, `policy` and `profile-plan` are utilities.

| Command | Experimental scope only |
|---|---|
| [`classical`](classical-spatial-workflow.md), [`nearest-space`](reference-point-patterns.md#empty-space-nearest-neighbour-and-j-agreement) | Rectangular observed K/L and F/G/J. CSR uncalibrated. |
| `cohort max-t`, [`study`](multiplex-study.md) | Two-group Max-T with [study limits](multiplex-study.md#evidence). |
| [`pathology spatial-study`](pathology-studies.md) | Fixed-bandwidth rectangular L-minus-r, excluding patient inference |
| [`project categorical-pair`](categorical-pairs.md) | Observed homogeneous border cross-K/L |
| [`numerics categorical-co-occurrence`](categorical-cooccurrence.md), [`graph group-centrality`](group-centrality.md) | Observed scores |
| [`numerics categorical-enrichment`](categorical-enrichment.md) | Counts and exact moments |
| [`bayes vector-semivariogram`](variograms.md) | Unweighted observed curve |
| [`spectrum preprocess`](spectrum-preprocessing.md#evidence) | Linear Bruker flex, five steps, summed bins |
| `inspect-slide`, `extract-region` | [Tested Aperio region](formats.md#public-image-check) |

## Method coverage

| Research workflow | Evidence and limits |
|---|---|
| [`analyze`, `batch`, `multimodal`](validation-methodology.md#scheduled-calibration) | Synthetic calibration only. No cohort validation or independent `analyze` implementation. Low power for one large focus on 16×16. `prepost` descriptive only. |
| [Joint embedding](joint-embedding.md) | No demonstrated benefit over concatenation in [39 ORION participants](validation-joint-embedding-orion.md) |
| `pathology` | Synthetic [maps](pathology-maps.md), [composition and scan](pathology-studies.md). [Architecture](pathology-architecture.md#evidence) lacks pathologist comparison. [Regional assays](regional-assay.md) hold out patients. |
| `bayes` | [Prior sensitivity](normal-mean-prior-sensitivity.md), [Thomas clusters](bayesian-thomas-cluster.md), [uncertain marks](uncertain-marks.md) (ORION, no interval coverage). Nonconverged fits diagnostic only. |
| [`spectrum feature-table` and `classifier`](classifier.md#evidence) | No patient-grouped, temporal or external validation |
| [Other families](research-workflows.md) | Synthetic and analytic checks |

- [Retinal K/L, g, cross-g, F/G/J](reference-point-patterns.md) (spatstat/pointpats) ·
  [Inhomogeneous K and GET](pathology-studies.md#reference-comparisons-on-published-cells).
- Moran/Geary comparisons use PySAL/ESDA, Squidpy and [SciPy](validation-schurch.md).
  Local Moran differs from conditional LISA. Max-T covers [35 CODEX](validation-schurch.md)
  and [100 IMC](validation-jackson.md) patients.
- Compartment mixing/contact/interface distance have Python/GEOS oracles.
  See [SPIAT and imcRtools](categorical-enrichment.md#comparison-with-imcrtools-and-spiat)
  and [SPACE](space.md#validation) for public comparisons.
- Strauss/Geyer, Thomas/Matérn and LGCP have synthetic or backend checks.
  [SBC coverage](validation-methodology.md#bayesian-simulation-based-calibration).
- [CSV/Parquet and AnnData](formats.md) round-tripped 1,107 Schürch cells exactly.
  [QuPath](qupath-import.md) · [CellViT](cellvit-import.md) · [MCMICRO](mcmicro-import.md) ·
  [Steinbock](steinbock-import.md).
- [Structure descriptors](structure-descriptors.md) · [CODEX reference errors](structure-descriptors.md#codex-reference-checks).

Synthetic checks cover [kernel fusion](multimodal-kernel-fusion.md),
[nematic order](nematic-orientation.md), [partial information](partial-information-decomposition.md),
[phase separation](phase-field.md), [transport](research-workflows.md#transport-alignment-bayes--fused-gromov-wasserstein),
diversity and Minkowski functionals (Python/scikit-image), and a six-cell Bernoulli
scan (exact enumeration within 1e-12).

Planned additions include a HoVer-Net adapter, ecological niche models and SPIAT distance comparisons.

## Out of scope

- Segmentation, upstream image-model training, learned niches (CellCharter, UTAG, BANKSY),
  community detection and scimap, Giotto, spicyR or MISTy pipelines.
- Native HistomicsTK, StarDist, Cellpose, Mesmer, InstanSeg and TIAToolbox formats,
  slide-model outputs (ABMIL, CLAM, TransMIL), OME-XML mapping and general SpatialData
  or OME-Zarr ingestion.

## Reading a result

Count patients once. Check the recorded null. Significance cannot establish causation.
Equivalence requires a prespecified margin and test.

## Known limitations

- `bayes anisotropic-gp-3d` reports `posterior_mean_anisotropy_metric` as
  `diag(1/mean(length_scale_axis)²)` in µm⁻².
- Crossed/nested `variance_partition` excludes fixed effects and differs from R².
- The real joint location–embedding pilot failed convergence.
- Python reference platform is Linux. Windows builds lack end-to-end tests.
