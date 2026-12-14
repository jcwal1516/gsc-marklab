# Validation methodology

Marklab checks its statistics in four ways. None of them shows clinical validity.

| Check | What it shows | When it runs |
| --- | --- | --- |
| `marklab smoke` | The pipeline finishes and gets known answers on synthetic patterns | On demand; ten replicates in CI on the main branch |
| [Scheduled calibration](#scheduled-calibration) | False-positive rates do not exceed the stated level, and planted structure is detected | Weekly (`.github/workflows/calibration.yml`) |
| [Bayesian simulation-based calibration](#bayesian-simulation-based-calibration) | Posterior ranks and interval coverage behave as they should under simulated parameters | Weekly (`.github/workflows/backend-calibration.yml`) |
| [Published-data comparisons](#published-data-reference-checks) | Numerical agreement with independent software on public data | On demand |

## Smoke suite

```sh
marklab smoke --suite multimodal --replicates 25 --out smoke-multimodal
marklab smoke --suite synthetic --replicates 100 --out smoke-marked
```

Each scenario generates synthetic input and runs it through the same engines and comparison
functions as the real commands.

- **`synthetic`** covers random, clustered, directional and dispersed labels, density and
  staining artifacts, loss of internal-control staining, fragmented tissue, rare cell types and
  mismatched before/after metadata.
- **`multimodal`** covers negative and positive controls for neighborhood enrichment,
  territories, cross-interaction and before/after change, registration limits, known
  transforms, and edge cases such as too few landmarks or an empty section.

A scenario passes when it finishes without an unexpected error and meets its expected outcome
in at least 80% of replicates (90% for the multimodal random-label control). `smoke.json`
reports each scenario's replicate counts, failures and criterion rate with a Wilson interval.

## Scheduled calibration

The production `analyze` and `multimodal` engines run on synthetic data whose labels satisfy the
null hypothesis by construction, and on planted alternatives.

| Workflow | Design |
| --- | --- |
| `analyze` | Shipped configuration with 39 permutations and a fresh seed per replicate. Five layouts of 256 to 1,600 cells (square, strip, ring with a hole, clusters, large square) at 10%, 25% and 50% marked; 2,000 replicates each. Power: foci of about nine cells, 500 replicates per layout. The statistic is the one-sided low-k spectral excess. |
| `multimodal` | Lymphocyte classes and MMR-abnormal marks placed at random. Two layouts at two prevalences, each read under all four source-section null models; 2,000 runs with 99 permutations. Power: the immune-association scenario, 500 runs. |

Acceptance was fixed before the runs. A null scenario fails when the lower end of its Wilson
interval for the rejection rate exceeds 5%, with a Bonferroni-adjusted z over the 16 null
scenarios of each workflow (z = 2.955). An alternative fails when the lower end of its 95%
interval for power is below 0.8. Every scenario must return a p-value in 95% of attempts.

Results of 10 October 2026 (macOS, release build):

| Scenarios | Result |
| --- | --- |
| `analyze` null: 5 layouts × 3 prevalences, plus 199 permutations | rejection 3.85%–6.2%; every lower bound below 5% |
| `analyze` small foci | power 95.2%–100% |
| `analyze` one large focus | detected in 0.6% of replicates on the 16 × 16 square, 100% on the other layouts |
| `multimodal` null: 2 layouts × 2 prevalences × 4 null models | rejection 1.2%–4.15% (conservative: small graphs give discrete null distributions) |
| `multimodal` immune association | power 500/500 under each null model |

```sh
MARKLAB_SHUFFLE_CALIBRATION_OUTPUT=<new-output-dir> \
  cargo +1.99.0 test --release --locked --package marklab --all-features --lib \
  shuffle_calibration -- --ignored --nocapture --test-threads=1
```

The same workflow runs the [pathology-study calibration](pathology-studies.md#calibration).

## Bayesian simulation-based calibration

The NumPyro SBC commands cover the Gaussian and Student-t patient hierarchies, the four
beta-binomial models, the Dirichlet-multinomial group model and the gridded LGCP. A fit that
misses the requested R-hat, ESS, E-BFMI, divergence or tree-depth policy contributes no ranks
and makes the whole calibration nonconverged. Replicates are never retried or removed.

## Published-data reference checks

- [Pathology spatial curves](pathology-studies.md#reference-comparisons-on-published-cells)
  against spatstat and GET on published retinal cell recordings.
- [Schürch CODEX](validation-schurch.md) (35 patients; also multiplex Moran/Geary) and
  [Jackson IMC](validation-jackson.md) (100 patients): patient Max-T against SciPy and NumPy.

## Limits

- Calibration uses synthetic layouts of up to 1,600 cells and fewer permutations than the
  default 999. It does not cover stratified permutation or real tissue.
- A non-significant primary endpoint does not rule out one large clone: the low-k endpoint uses
  wavelengths up to 0.33 of the window diagonal. Inspect the marked-cell map.
- With a fixed seed, patterns with equal cell and marked counts share one set of null labels.
  Its size differs from alpha with standard deviation about `sqrt(alpha (1 - alpha) / (B + 1))`:
  0.007 at 999 permutations, 0.034 at 39.
- Size and power evidence alone does not move `analyze` or `multimodal` beyond Research.
- The before/after margin is descriptive and is not an equivalence test.
