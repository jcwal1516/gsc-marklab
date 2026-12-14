# Pathology studies

Three workflows that compare patients, not cells. All run in Rust.

| Command | Question |
| --- | --- |
| `pathology composition` | Do cell-type proportions and densities differ between patient groups, and does the answer depend on the grid used to count cells? |
| `pathology spatial-study` | How are cells arranged relative to local density (L, g, cross-type g), and do those curves differ between groups? |
| `pathology scan` | Which circular region of each slide is most enriched in a cell type, and could a region that extreme arise by chance? |

```sh
marklab pathology composition --recipe examples/pathology-studies/composition.json --out output/composition
marklab pathology spatial-study --recipe examples/pathology-studies/spatial-study.json --out output/spatial-study
marklab pathology scan --recipe examples/pathology-studies/scan.json --out output/scan
```

The output directory must be new or empty. From Rust, use the `analyze_pathology_*` and
`publish_pathology_*` functions in `marklab::pathology`.

## Recipe

JSON with `format`, `version: 1`, `study`, `design` and `limits`; unknown fields are errors.
The examples are synthetic, and `examples/pathology-studies/generate.py` recreates them.

| Field | Contents |
| --- | --- |
| `format` | `marklab.pathology_composition_recipe`, `marklab.pathology_spatial_study_recipe` or `marklab.pathology_scan_recipe` |
| `study` | `study_id`, `phenotypes` (cell types in order, with provenance) and `slides` |
| slide | `slide_id`, `patient_id`, `group`, `coordinate_frame_id`, an observation window (MultiPolygon) and cells |
| cell | `id`, `x_um`, `y_um`, `phenotype` (one definite type) and `stratum` |
| `limits` | `maximum_cells`, `maximum_work`, `maximum_geometry_vertices`, `maximum_tiles`, `memory_budget_bytes` |

## Composition and density

Counts and observed area are pooled over each patient's slides. Density is cells per mm².

- `geometric_balance`: `sqrt(a*b/(a+b))` times the difference between the mean log counts of
  two non-overlapping groups of cell types, of sizes `a` and `b`.
- `amalgamated_log_ratio`: the log ratio of the two groups' total counts.
- A zero count makes either value unavailable. Marklab adds no pseudocounts.
- **Grid sensitivity (MAUP).** For each named square width and offset in `design.maup`, the
  area-weighted variance of one cell type's density across grid squares clipped to the window.
- **Inference.** All available densities, balances and grid results form one Max-T family
  across patients. Bootstrap intervals resample patients within groups, per measurement.

Outputs: `result.json`, `patients.csv`, `contrasts.csv`, the clipped grids as GeoJSON,
`maup.svg` and `report.md`.

## Spatial curves

| Design field | Choices |
| --- | --- |
| `statistic` | `l_minus_r` (Besag's L(r) − r, one cell type), `g_minus_one` (pair correlation g(r) − 1), `cross_g_minus_one` (g(r) − 1 from a `source` type to a different `target` type) |
| `intensity.model` | `gaussian` (kernel estimate with `bandwidth_um`; for `l_minus_r`, `bandwidth_candidates_um` selects one by leave-one-out likelihood) or `binary_compartments` (two compartments, such as tumor and stroma, that tile the window) |
| `intensity.null_mode` | `plugin` keeps the estimated density; `refit` (experimental) re-estimates it for every simulated pattern; `conditional_compartments` holds each compartment's cell count fixed |

- Edge effects use border correction. Each patient's curve is the area-weighted mean of their
  slide curves on a distance axis every slide supports.
- **Intensity convention.** The model conditions on the cell count `n`. A leave-one-out kernel
  sum estimates `(n-1) f(u)`, so Marklab multiplies it by `n/(n-1)`. spatstat's `density.ppp`
  uses the raw sum, the Poisson convention. `theoretical_k = pi r^2` and `theoretical_g = 1`
  are Poisson reference curves, not the fixed-count simulation null.
- **Three p-values.** The within-slide global envelope test, its Bonferroni combination across
  slides, and the patient-group comparison (a functional L2 test that shuffles whole patients).
- **Sparse cell types.** The optional `support_rule` of kind `expected_pair_count` requires
  `centers(r) × partners / area × A(r)` to reach `minimum_expected_pairs` at every radius and
  redraws simulations that lack eligible centers, up to `maximum_draws_per_simulation` times.

Outputs: `result.json`, `patient-curves.csv`, `slide-curves.csv`, `curves.svg`, `report.md` and
`null-curves.json`, which holds each slide's observed and simulated curves.

## Enrichment scans

- Every eligible cell is a candidate center for each radius in `radii_um`. A circle needs at
  least two eligible cells inside and two outside, and at most half of them inside.
- The score is the sum over strata of the Bernoulli log-likelihood ratio for a higher rate of
  `positive_phenotype` inside the circle than outside.
- The test shuffles labels within each stratum and reruns the whole search. The p-value is
  `(1 + shuffles scoring at least as high) / (B + 1)`, Bonferroni-corrected across slides.

Outputs: `result.json`, `scans.csv`, `strata.csv`, an SVG and GeoJSON per slide, and `report.md`.

## Calibration

`pathology_studies_prespecified_calibration` runs 23 synthetic scenarios: 1,000 replicates per
null scenario, 250 per alternative, 199 inner replicates. A null scenario fails when the lower
Wilson bound of its rejection rate, Bonferroni-adjusted over the 15 null scenarios, exceeds
0.05. An alternative fails when its lower 95% bound is below 0.8. The weekly calibration
workflow runs it. In the recorded run the sparse cross-type g null, which uses the support
rule, rejected in 32 of 693 available attempts (0.046; Wilson 95% 0.033–0.065).

```sh
MARKLAB_STAT_CALIBRATION_OUTPUT=<new-file> \
  cargo +1.99.0 test --release --locked --package marklab --test pathology_studies_calibration \
  pathology_studies_prespecified_calibration -- --ignored --exact --nocapture --test-threads=1
```

## Reference comparisons on published cells

`pathology spatial-study` was compared with `spatstat.explore` 3.8-3 and GET 1.0-9 on the
rabbit amacrine and cat beta ganglion cell recordings in `spatstat.data` 3.1-9: six cases
(all, on and off cells of each), 96 radii.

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

The R package versions are pinned in `tests/fixtures/inhomogeneous_spatial/reference-packages.tsv`.
spatstat's default `Kinhom` pipeline uses the raw-sum convention and renormalizes, and differs
from Marklab by 4.18% to 21.1%.

## Limits

- Research tier, except fixed-bandwidth L-minus-r in rectangular windows, which is Experimental
  ([capabilities](capabilities.md#command-maturity)).
- The comparison covers the plug-in L-minus-r null only. `g`, cross-type `g`, refitted and
  compartment nulls and irregular windows have no package comparison.
- `refit` does not by itself guarantee correct false-positive rates.
- Calibration checks one within-slide p-value. Patient curves and the across-slide combination
  are not calibrated on a real cohort.
- A scan circle is a search region, not a lesion boundary, and only the best circle is tested.
