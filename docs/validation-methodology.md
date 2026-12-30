# Validation methodology

Software checks cannot establish clinical validity.

## Smoke suite

```sh
marklab smoke --suite multimodal --replicates 25 --out smoke-multimodal
marklab smoke --suite synthetic --replicates 100 --out smoke-marked
```

On demand or ten replicates on main CI. Production engines and comparisons must finish
without unexpected errors. `multimodal` cases must meet expectations in ≥80% of replicates
(random labels ≥90%). `synthetic` cases check replicate means, required flags and a loose
type-I limit (0.15 from 100 replicates). `smoke.json` gives attempts, failures, rate and Wilson interval.

- `synthetic` tests random, clustered, directional and dispersed labeling, density/stain
  artifacts, lost control staining, fragmentation, rare types and pre/post metadata mismatch.
- `multimodal` tests enrichment, territories, cross-interactions, pre/post change and
  registration with positive/negative controls, known transforms, few landmarks and empty sections.

## Scheduled calibration

[Weekly](../.github/workflows/calibration.yml), 2,000 replicates/null and 500/alternative.
Each workflow requires ≥95% valid p-values, rejection Wilson lower bound ≤5%
(Bonferroni z=2.955 over 16 nulls), power 95% lower bound ≥0.8 where required.

### Results, 10 October 2026 (macOS release)

- `analyze` one-sided low-k excess, defaults except one thread, fresh seed each run,
  39 unstratified permutations. Square, strip, ring, clusters and large square
  (256–1,600 cells) × 10/25/50% marked, plus 16×16 at 25% with 199 permutations.
  Null rejection 3.85–6.2%, all lower bounds <5%. At 25% marked, ~9-cell foci gave
  95.2–100% power. One large focus (descriptive) gave 0.6% on 16×16, 100% elsewhere.
- `multimodal` random lymphocyte classes and MMR-abnormal marks, two layouts × two
  prevalences × four source-section nulls, 99 permutations. Rejection 1.2–4.15%
  (small graphs give discrete nulls). Immune association detected 500/500 per model.

```sh
MARKLAB_SHUFFLE_CALIBRATION_OUTPUT=<new-output-dir> \
  cargo +1.99.0 test --release --locked --package marklab --all-features --lib \
  shuffle_calibration -- --ignored --nocapture --test-threads=1
```

[Pathology calibration](pathology-studies.md#calibration) runs alongside.

## Bayesian simulation-based calibration

[Weekly](../.github/workflows/backend-calibration.yml) [Nextest profile](../.config/nextest.toml)
covers SBC, prior sensitivity and backend agreement. Native normal-mean, SBI and causal
sensitivity stay in PRs. Register test modules in `tests/<group>/main.rs` for prefix filtering.

NumPyro SBC checks Gaussian/Student-t patient hierarchies, four beta-binomial models,
Dirichlet-multinomial groups, gridded LGCP, arbitrary-window IPP and LGCP, single and
replicated conditional marks, and replicated arbitrary-window LGCP (fixed, inferred and
multitype inferred kernels). R-hat, ESS, E-BFMI, divergence or depth
failure omits ranks and invalidates convergence. Never retry or remove replicates.

## Published-data reference checks

[Retinal spatstat/GET](pathology-studies.md#reference-comparisons-on-published-cells) weekly.
[Schürch](validation-schurch.md) and [Jackson](validation-jackson.md) Max-T on demand.

## Limits

Research only. Marked tests lack calibration on patients, with stratification or at the default 999 permutations.
Inspect the map for large clones beyond `spectrum.max_interpretable_scale_um`. Equal cell/mark counts and
seed share null labels. Size SD ≈`√(α(1−α)/(B+1))` (0.007 at 999, 0.034 at 39).
Pre/post margins are descriptive.
