# Pathology studies

Composition and spatial curves compare patients. Scans test individual slides.
Rust `marklab::pathology::{analyze_pathology_*, publish_pathology_*}`. Use new or empty outputs.

```sh
marklab pathology composition --recipe examples/pathology-studies/composition.json --out output/composition
marklab pathology spatial-study --recipe examples/pathology-studies/spatial-study.json --out output/spatial-study
marklab pathology scan --recipe examples/pathology-studies/scan.json --out output/scan
```

## Recipe

[Strict v1 schema and limits](../src/pathology_study/common.rs) ·
[Recipe formats and synthetic generator](../examples/pathology-studies/generate.py).
Use ordered phenotypes with provenance, one definite type per cell and MultiPolygon
windows. Every run writes `result.json` and `report.md`.

## Composition and density

Pool counts and observed mm² per patient. For disjoint phenotype sets of sizes a,b,
`geometric_balance` multiplies the mean log-count difference by `√(ab/(a+b))`.
`amalgamated_log_ratio` uses totals. Zero counts make ratios unavailable. No pseudocount.
`design.maup` gives area-weighted density variance across clipped squares per width/offset.
One Max-T family covers available endpoints. Bootstrap patients within groups per measure.

`patients.csv` · `contrasts.csv` · grid GeoJSON · `maup.svg`

## Spatial curves

`statistic` = `l_minus_r`, `g_minus_one` or `cross_g_minus_one` (distinct source/target).
Border correction, area-weighted slide means per patient. Every slide must support every
declared radius, otherwise its patient and the group comparison are unavailable.

- Set `intensity.model` to `gaussian` with `bandwidth_um` (L can select
  `bandwidth_candidates_um` by leave-one-out likelihood) or `binary_compartments`
  tiling the window. Condition on n, multiplying the `density.ppp` raw leave-one-out sum `(n−1)f` by `n/(n−1)`.
  `theoretical_k=πr²` and `theoretical_g=1` are Poisson references.
- For `intensity.null_mode`, `plugin` fixes intensity. Experimental `refit` re-estimates it each draw
  without guaranteeing correct size. `conditional_compartments` fixes compartment counts.
- Optional `support_rule` kind `expected_pair_count` requires
  `centers(r) × partners × A(r)/area ≥ minimum_expected_pairs` everywhere. A(r) is πr² for L
  and `π((r+h)²−max(0,r−h)²)` for g with bandwidth h. Centers lie at least r (L) or r+h (g)
  from the boundary.
  Redraw simulations lacking eligible centers at observed radii. `maximum_draws_per_simulation` includes the first draw.
  Exhaustion makes inference unavailable.
- P-values cover slide envelopes, Bonferroni across slides and functional L2
  patient-label permutation. Only the within-slide test has synthetic calibration.

`patient-curves.csv` · `slide-curves.csv` · `curves.svg` · `null-curves.json` (observed and simulated)

## Enrichment scans

Center `radii_um` circles on eligible cells. Require ≥2 eligible cells on each side
and ≤half inside. Maximize summed stratum-wise Bernoulli log likelihood ratio for
excess `positive_phenotype` inside. Repeat search under within-stratum label shuffles.
`p=(1+#{null≥maximum})/(B+1)`, Bonferroni across slides. Only the winner is tested.
The circle cannot delineate a lesion.

`scans.csv` · `strata.csv` · per-slide SVG and GeoJSON

## Calibration

Weekly 23 scenarios × 199 inner replicates. For 15 nulls (1,000 trials each)
require Bonferroni-adjusted Wilson lower rejection bound ≤0.05. Alternatives
(250 trials) require 95% lower power bound ≥0.8. Sparse cross-g with support rule
rejected 32/693 available (0.046, Wilson 95% 0.0329–0.0645).

```sh
MARKLAB_STAT_CALIBRATION_OUTPUT=<new-file> \
  cargo +1.99.0 test --release --locked --package marklab --test pathology_studies_calibration \
  pathology_studies_prespecified_calibration -- --ignored --exact --nocapture --test-threads=1
```

## Reference comparisons on published cells

`spatstat.data` 3.1-9 rabbit amacrine and cat beta ganglion cells (all/on/off),
96 radii. [Pinned setup](reference-point-patterns.md). Experimental scope covers
fixed-bandwidth plug-in rectangular L-minus-r only.

| Check | Worst error | Tolerance |
| --- | ---: | ---: |
| K against `Kinhom` (border, `renormalise=FALSE`) given Marklab's intensities, scaled | 2.59e-11 | 1e-10 |
| Gridded intensity against an analytic Gaussian calculation, relative | 0.0475% | 0.1% |
| GET `global_envelope_test(type = "erl")` on the exported null curves: p-value | 2.08e-17 | 1e-12 |
| The same: envelope bounds, scaled | 5.08e-15 | 1e-12 |

```sh
R_LIBS=target/reference-r-library Rscript \
  tests/fixtures/inhomogeneous_spatial/compare_spatstat.R target/debug/marklab <output-dir>
```

Default `Kinhom` uses raw sums and renormalization, differing by 4.18–21.1%.
No package comparison for standard-border g/cross-g, irregular windows, refits or compartment nulls.
