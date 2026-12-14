# What Marklab can do

Each command, how far its evidence goes, and what was checked against what.
`marklab <command> --help` shows the options.

## Evidence tiers

- **Research:** a synthetic known-answer check, with documented assumptions.
- **Experimental:** Research, plus agreement with an independent implementation or analytic
  result, and a public real-data demonstration.
- **Core:** Experimental, plus calibration across several tissue shapes and label prevalences,
  a public cohort with real patient groups, and a stable output format.

No command meets Core yet. The values `experimental`, `research_only`, `established` and
`validated` used by `marklab policy` are supplied by the caller and are unrelated to these
tiers.

## Command maturity

A row covers the command and its subcommands unless a more specific row follows.

| Command | Tier | Evidence and limit |
|---|---|---|
| `analyze`, `batch` | Research | [Shuffle calibration](validation-methodology.md#scheduled-calibration): size 3.9%–6.2% across five layouts and three prevalences, power ≥ 95% for small foci. A clone covering a quarter of a small window was detected in 0.6% of replicates. No independent implementation or patient cohort. |
| `classical` | Experimental for observed K/L on a rectangle; Research for CSR inference | Agrees with spatstat on public patterns. The CSR test is not calibrated. |
| `nearest-space` | Experimental for observed F/G/J on a rectangle; Research for inference | Exact F/G and matched J against spatstat on public patterns. |
| `prepost` | Research | Describes change between two sections. Not a paired or equivalence test. |
| `multimodal` | Research | [Shuffle calibration](validation-methodology.md#scheduled-calibration) of lymphocyte/MMR enrichment under four null models: size 1.2%–4.2%, full power on the immune-association scenario. No paired H&E/IHC cohort. |
| `multimodal joint-embedding` | Research | [ORION run on 39 participants](validation-joint-embedding-orion.md) showed no benefit over concatenation. [Method](joint-embedding.md). |
| `cohort` | Experimental for two-group `max-t`; Research for other designs | Max-T agrees with independent code on Schürch and Jackson. |
| `study` | Experimental for `binary_symmetric_including_isolates` Moran/Geary with two-group Max-T; Research otherwise | [Schürch multiplex cohort](validation-schurch.md). |
| `pathology maps`, `pathology composition`, `pathology scan` | Research | Hand examples and synthetic calibration. No public demonstration. |
| `pathology spatial-study` | Experimental for fixed-bandwidth rectangular L-minus-r; Research otherwise | Retinal K/L agreement. Patient groups, g, irregular windows and fitted nulls are not covered. |
| `pathology architecture` | Research | Exact geometric checks. No real data or pathologist comparison. |
| `pathology regional-assay` | Research | [Patient-held-out evaluation](regional-assay.md). |
| `bayes` | Research | Model-specific analytic, SBC and backend checks. A nonconverged fit is diagnostic only. |
| `bayes fit-uncertain-multitype-mark` | Research | Numerical checks and a run on real ORION tile probabilities. No interval-coverage evidence. [Inputs](uncertain-marks.md). |
| `bayes vector-semivariogram` | Experimental for the unweighted observed curve | [SciKit-GStat agreement](variograms.md). Descriptive; it fits no Bayesian model. |
| `project` | The tier of the method it caches | Caching does not change maturity. |
| `project categorical-pair` | Experimental for directed homogeneous cross-K/L with border correction; Research otherwise | [spatstat `Kcross` agreement](categorical-pairs.md) in four directions. |
| `numerics categorical-co-occurrence` | Experimental for observed scores | [Squidpy agreement](categorical-cooccurrence.md). No null. |
| `numerics categorical-enrichment` | Experimental for counts and exact moments; Research for Monte Carlo inference | [Public count and moment agreement](categorical-enrichment.md). |
| `graph group-centrality` | Experimental for the three observed scores | [Squidpy/NetworkX agreement](group-centrality.md). No inference. |
| `space` | Research | [R SPACE agreement](space.md#validation) on its tutorial table. Exploratory ranking; the transMI null is not calibrated patient-level inference. |
| `spectrum preprocess` | Experimental for linear-mode Bruker flex reading, the five steps and summed binning; Research for reflector mode and area binning | [Agreement with readBrukerFlexData, MALDIquant and flexAnalysis](spectrum-preprocessing.md#evidence) on 11,055 RKI acquisitions. |
| `spectrum feature-table`, `classifier fit`, `classifier predict` | Research | [scikit-learn agreement](classifier.md#evidence). No patient-grouped, temporal or external validation. |
| `inspect-slide`, `extract-region` | Experimental for the tested Aperio region; Research for other codecs | OpenSlide pixel agreement. |
| `graph`, `numerics`, `topology`, `spatial3d`, `simulate`, `neural`, `causal`, `longitudinal`, `registration` | Research | Synthetic and analytic checks only. [Research workflows](research-workflows.md). |
| `smoke`, `backend doctor`, `policy`, `profile-plan` | Utility | No scientific evidence. `backend doctor` checks the installation, not model suitability. |

## Method coverage

Errors are worst cases against the reference.

| Method | Checked against | Result |
|---|---|---|
| Homogeneous K/L, border correction | spatstat, pointpats | K ≤4.05e-16, L ≤2.85e-14 µm (limit 1e-10) on public amacrine/betacells. [Details](reference-point-patterns.md). |
| Translation and isotropic K/L | spatstat `Kest` | K ≤8.51e-15, L ≤8.53e-14 µm (limit 1e-10). |
| Inhomogeneous K/L | spatstat `Kinhom` | ≤2.59e-11 (limit 1e-10) on six retinal cases, 96 radii. [Details](pathology-studies.md#reference-comparisons-on-published-cells). |
| Pair correlation g | spatstat `pcf` | Homogeneous g ≤3.40e-15; directed cross-g pair sums ≤1.91e-15 (limit 1e-10). Discretized `pcfcross` curves differ by up to 1.16e-3. No single-type inhomogeneous g comparison. [Details](reference-point-patterns.md#pair-correlation-agreement). |
| Directed cross-type K/L | spatstat `Kcross` | K ≤4.21e-16, L ≤4.27e-14 µm (limit 1e-10) in four directions. Inhomogeneous cross-K is not supported. [Conventions](categorical-pairs.md). |
| G, F and J | spatstat `Fest`, `Gest` | Exact F/G on a 64×64 probe grid and an exact J ratio. Not compared with `Jest`. [Details](reference-point-patterns.md#empty-space-nearest-neighbour-and-j-agreement). |
| ERL global envelopes | GET 1.0-9 | p-values ≤2.08e-17, bounds ≤5.08e-15 on six retinal cases and one synthetic case. |
| Strauss/Geyer, Thomas/Matérn, LGCP | spatstat, PyMC/NumPyro | Synthetic and backend checks; 200-replicate SBC for the [Thomas cluster model](bayesian-thomas-cluster.md), whose real-data fits mixed slowly. |
| Neighborhood enrichment | Squidpy, imcRtools 1.16.0, exact moments | Exact counts on 1,107 CODEX cells; moments ≤2.85e-16 (limit 1e-12); imcRtools statistic ≤3.6e-15, p-values within 0.0158. Monte Carlo z-scores are unassessed. [Details](categorical-enrichment.md#comparison-with-imcrtools-and-spiat). |
| Co-occurrence | Squidpy `gr.co_occurrence` | Exact counts; ≤3.56e-15 at four radii. [Details](categorical-cooccurrence.md). |
| SPACE cisMI and transMI | R SPACE at commit 94f0a0f | Census identical; co-information ≤1.4e-15 for 2,700 ensembles; modularity ≤6.0e-16. [Details](space.md#validation). |
| Moran's I, Geary's C | PySAL/ESDA, Squidpy | ≤2.50e-15 on [70 CODEX fields](validation-schurch.md). Local Moran is Research: its shuffling differs from conditional LISA. |
| Group centrality | Squidpy, NetworkX | ≤3.34e-16 on [19 CODEX cell groups](group-centrality.md). |
| Patient-group Max-T | SciPy/NumPy | Agrees on [35 CODEX](validation-schurch.md) and [100 IMC](validation-jackson.md) patients. |
| Compartment mixing, contact, interface distance | Python/GEOS oracles, SPIAT 1.12.1 | Synthetic oracles. SPIAT mixing scores are equal for 33 public cell-type pairs. |
| Epithelial architecture, invasive front | Analytic geometry | Exact on synthetic shapes. No real data. [Details](pathology-architecture.md). |
| QuPath nuclei | Independent shoelace calculation | 168 exact IDs and classes; centroid ≤2.85e-14 µm (limit 1e-9). [Details](qupath-import.md). |
| CellViT embeddings | Published vectors | 128 real CellViT-SAM-H vectors pass exact NPY and columnar checks. Native `cells.json` is not read. [Details](cellvit-import.md). |
| MCMICRO, Steinbock tables | Upstream outputs | [MCMICRO](mcmicro-import.md): 1,621 public tonsil cells match the mask exactly. [Steinbock](steinbock-import.md): exact Object joins on a mock fixture. |
| AnnData `.h5ad` | AnnData 0.12.4 | Exact round trip of 1,107 Schürch cells. In-memory only. |
| CSV and Parquet cell tables | Arrow/Parquet | Exact round trip of 1,107 cells. [Formats](formats.md). |
| Whole-slide pixels | OpenSlide | Public Aperio SVS within lossy-codec limits. No OME-XML mapping. [Details](formats.md#public-image-check). |
| Structure factor, `H`, `α` | structure-factor 2.2.1 | `S` ≤3.5e-13, `H` ≤2.2e-8, `α` ≤3.7e-6 on five CODEX squares. Rectangles only. [Details](structure-descriptors.md#structure-factor-and-hyperuniformity-numerics-hyperuniformity). |
| Lacunarity, box-counting dimension | gblemp 1.1-9, R box count | ≤8.3e-13 and ≤1.1e-15 on 40 CODEX masks. [Details](structure-descriptors.md#box-counting-dimension-and-lacunarity-numerics-lacunarity-fractal-dimension). |
| Landy–Szalay | TreeCorr 5.1.4 | Identical pair counts on 15 CODEX patterns. [Details](structure-descriptors.md#landyszalay-two-point-correlation-numerics-landy-szalay). |
| Morisita dispersion | vegan 2.7-6 | Index ≤2.0e-16, p-value ≤5.8e-15 on 30 CODEX cases. [Details](structure-descriptors.md#morisita-quadrat-dispersion-numerics-morisita-dispersion). |
| Variograms | SciKit-GStat | ≤3.98e-15 (limit 1e-12) on 1,107 CODEX cells. [Details](variograms.md). |
| Ordinary kriging | SciKit-GStat 1.0.23 | Predictions ≤4.2e-14, variances ≤4.9e-15 (limit 1e-8) on 600 CODEX cells. [Details](structure-descriptors.md#ordinary-kriging-numerics-ordinary-kriging). |
| Mapper | KeplerMapper 2.1.0 | 12 identical graphs. [Details](structure-descriptors.md#mapper-graph-of-cell-features-numerics-mapper-graph). |
| Bond-orientational order | freud 3.6.1 | ψ₆ ≤2.2e-16 in double precision; freud's single-precision values differ by up to 7.0e-4. [Details](structure-descriptors.md#bond-orientational-order-numerics-bond-orientational-order). |
| Mutual information | scikit-learn 1.9.1 | 59 of 60 cases ≤3.6e-14; one differs by 1.07e-5 on a tie. [Details](structure-descriptors.md#mutual-information-between-two-marks-numerics-mutual-information). |
| Persistent homology | GUDHI 3.13.0 | GUDHI is the implementation, so there is no independent comparison. |
| Kulldorff Bernoulli scan | Exact enumeration | Six-cell case: score within 1e-12. No public data. |
| Diversity, Minkowski functionals | Python oracle, scikit-image | Synthetic only. |
| Optimal transport, fused Gromov–Wasserstein | Python Optimal Transport | Known answers. [Details](research-workflows.md#transport-alignment-bayes--fused-gromov-wasserstein). |
| [Kernel fusion](multimodal-kernel-fusion.md), [nematic order](nematic-orientation.md), [partial information decomposition](partial-information-decomposition.md), [Cahn–Hilliard](phase-field.md) | Analytic controls | Synthetic only. |
| 3-D, causal, longitudinal, simulation, SBI | Analytic examples | Synthetic only. [Research workflows](research-workflows.md). |

**Planned:** a HoVer-Net adapter, ecological niche models, and a comparison with SPIAT's
distance metrics.

**Out of scope:** segmentation and model training; the scimap, Giotto, spicyR and MISTy
pipelines; learned niches (CellCharter, UTAG, BANKSY) and community detection; the native
formats of HistomicsTK, StarDist, Cellpose, Mesmer, InstanSeg and TIAToolbox; slide-model
outputs (ABMIL, CLAM, TransMIL); OME-XML mapping; general SpatialData and OME-Zarr ingestion.

## Reading a result

- A significant result shows incompatibility with its null. It does not explain why.
- A non-significant difference does not show two groups are the same. Use an equivalence test
  with a margin chosen in advance.
- When comparing patients, count patients, not cells.
- The nulls differ: CSR moves points, random labeling shuffles marks on fixed points, a fitted
  model generates from its fit. The result records which one was used.

## Known limitations

- `bayes advanced-cluster` mixes slowly on dense cell aggregates: on three public B-cell
  spots, one of four fits converged. See the
  [Thomas cluster model](bayesian-thomas-cluster.md).
- `bayes anisotropic-gp-3d`: `posterior_mean_anisotropy_metric` is
  `diag(1 / mean(length_scale_axis)^2)`, a plug-in value in inverse square micrometers.
- The crossed/nested hierarchy's `variance_partition` excludes fixed effects. It is not
  R-squared.
- A real-data pilot of the joint location–embedding model did not converge.
- The 25% gridding-sensitivity threshold is a guide, not an agreement test.
- Linux is the reference platform for the Python backends. Windows binaries are built but not
  tested end to end.
