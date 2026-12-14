# Point-pattern structure descriptors

These commands describe how cells, or a mask drawn from them, are arranged in a tissue window.
All are at the Research tier ([tiers](capabilities.md)): each has a reference comparison and
none has patient-level inference. The Rust API is `marklab::structure`.

```sh
marklab numerics morisita-dispersion --input request.json --out result.json
```

Every `numerics` command below takes these two arguments and a strict JSON request named after
the command (`marklab.morisita_dispersion_request`, version `1`). Evidence uses public Schürch
et al. CODEX cells (CC BY 4.0) and tolerances fixed beforehand; see each script's header.

## H&E hematoxylin Euler-curve example

For each optical-density threshold, the example counts connected hematoxylin components minus
enclosed holes in an H&E tile ([Dłotko and Gurnari 2023](https://doi.org/10.1093/gigascience/giad094)).
Run it in the [Python worker environment](python-backends.md):

```sh
"$MARKLAB_PYTHON" examples/he_euler_curve.py --tile tile.tif \
  --hematoxylin-vector 0.650 0.704 0.286 --eosin-vector 0.072 0.990 0.105 \
  --white-rgb 255 255 255 --foreground-connectivity 4 \
  --threshold 0.4 --threshold 0.7 --threshold 1.0 --out hematoxylin-euler-curve.csv
```

The CSV has one row per threshold with the Euler number and pixel counts. `--support mask.png`
restricts the foreground to a binary mask. Calibrate the stain vectors for your rendering
pipeline, and compare tiles only at the same resolution and thresholds. On public PUMA
melanoma ROI 008 (1,024 × 1,024, four-connectivity) the Euler numbers are 904, 650 and 362.

## Morisita quadrat dispersion (`numerics morisita-dispersion`)

Measures whether cells of one type clump or spread evenly, from counts in equal square
quadrats that lie wholly inside the window.

- **Index:** with `q` quadrats, counts `n_i` and `N = Σ n_i`,
  `I = q Σ n_i(n_i − 1) / (N(N − 1))`: near 1 for random placement, above 1 for clumping,
  below 1 for regularity. The chi-square statistic is `I(N − 1) + q − N` on `q − 1` degrees
  of freedom; the Smith-Gill standardized index is also reported.
- **Evidence:** 30 cases (three cell types, ten spots, 100 µm quadrats) agree with
  `vegan::dispindmorisita` 2.7-6: identical counts, index within 2.0e-16 (tolerance 1e-12)
  and p-value within 5.8e-15 ([`compare_vegan.R`](../tests/fixtures/morisita/compare_vegan.R)).
- **Limits:** the index depends on the quadrat width and origin, so fix them in advance. The
  chi-square test assumes independent Poisson counts.

## Ordinary kriging (`numerics ordinary-kriging`)

Predicts a cell-level value at new locations from nearby cells and checks it on held-out blocks.

- **Variogram:** you supply it; the command does not fit one. Exponential
  `γ(h) = b + c(1 − e^{−h/a})`, spherical `b + c(1.5h/a − 0.5(h/a)³)` up to `h = a` and
  `b + c` beyond, or Gaussian `b + c(1 − e^{−h²/a²})`; nugget `b`, partial sill `c`, range `a`.
- **Prediction:** weights solve `[Γ 1; 1ᵀ 0][λ; μ] = [γ₀; 1]` over the nearest cells within
  the search radius; the kriging variance is `Σλᵢγ₀ᵢ + μ`. Each block is also predicted from
  the others: a good model has mean squared standardized error near 1 and coverage near 0.95.
- **Evidence:** on 600 cells (log1p CD45, spot reg001_A), predictions agree with SciKit-GStat
  1.0.23 within 4.2e-14 and variances within 4.9e-15 (tolerance 1e-8)
  ([`compare_skgstat.py`](../tests/fixtures/kriging/compare_skgstat.py)).
- **Limits:** assumes a constant mean and a stationary isotropic variogram. Neither is tested.

## Bond-orientational order (`numerics bond-orientational-order`)

Measures how regularly the directions from a cell to its neighbors repeat, such as the
six-fold packing of epithelium.

- **Definition:** `ψ_k(i) = (1/n_i) Σ_j e^{ikφ_ij}`, with `φ_ij` the angle from cell `i` to
  neighbor `j`. `|ψ_k(i)|` is 1 when bonds repeat every `2π/k`. Neighbors: the nearest cells or
  all within a radius. A cell closer to the boundary than its farthest neighbor is excluded.
- **Evidence:** on 734 tumor cells in three spots, ψ₆ computed in double precision on freud
  3.6.1's neighbor lists equals Marklab's within 2.2e-16. freud's own single-precision values
  differ by up to 7.0e-4 and failed the single-precision bound in five of six cases
  ([`compare_freud.py`](../tests/fixtures/bond_order/compare_freud.py)).
- **Limits:** no test against a null arrangement. Cell size and segmentation affect the angles.

## Box-counting dimension and lacunarity (`numerics lacunarity-fractal-dimension`)

Describes how a binary mask (rows of `0` and `1`, with a pixel size) fills space across scales.

- **Box counting:** `N(s)` counts the boxes of side `s` that contain foreground. The
  dimension is the negative least-squares slope of `ln N(s)` on `ln s`.
- **Lacunarity:** gliding-box `Λ(s) = E[M²] / E[M]²` over every `s × s` box inside the mask,
  with `M` the foreground pixel count (Allain and Cloitre 1991). It is 1 for a uniform mask
  and grows as mass gathers into clumps and gaps.
- **Evidence:** 40 masks (four cell types, ten spots) agree with
  `lacunaritycovariance::gblemp` 1.1-9 within 8.3e-13 (tolerance 1e-12)
  ([`compare_lacunaritycovariance.R`](../tests/fixtures/lacunarity/compare_lacunaritycovariance.R)).
- **Limits:** every pixel counts as observed, so crop the raster to tissue. The dimension is a
  slope over the chosen box sizes, without uncertainty; it does not show the mask is fractal.

## Mutual information between two marks (`numerics mutual-information`)

Asks whether one cell measurement carries information about another, in any form of
dependence, against a null that keeps spatial autocorrelation.

- **Estimate:** Kraskov–Stögbauer–Grassberger algorithm 1 with the requested `k`, on marks
  divided by their standard deviation, in nats and unclipped.
- **Null:** `variogram_matching` builds surrogates of the second mark that keep its values and
  empirical semivariogram (Viladomat et al. 2014; Burt et al. 2020). `block_permutation`
  permutes within square blocks. The p-value is `(1 + #{null ≥ estimate}) / (draws + 1)`.
- **Evidence:** 59 of 60 cases agree with scikit-learn 1.9.1 within 3.6e-14; one failed by
  1.07e-5 on a tied value. On independent autocorrelated Gaussian fields, variogram matching
  rejected at 0.040–0.065 (nominal 0.05) and ordinary permutation at up to 0.89
  ([`compare_sklearn.py`](../tests/fixtures/mutual_information/compare_sklearn.py)).
- **Limits:** identical values break the estimator, so restrict zero-inflated intensities to
  positive cells. The calibration covers one spot's geometry and Gaussian fields.

## Mapper graph of cell features (`numerics mapper-graph`)

Summarizes cell phenotype space along one chosen axis, the lens, as a graph (Singh et al. 2007).

- **Construction:** `n` intervals with overlap fraction `p` cover the lens range. Within each
  interval, cells whose feature vectors lie within a distance threshold are linked, and each
  connected component is a node. Nodes that share enough cells are joined.
- **Evidence:** 12 graphs on three spots (two lenses, two covers) are identical to
  KeplerMapper 2.1.0 with `DBSCAN(eps=1.5, min_samples=1)`
  ([`compare_kmapper.py`](../tests/fixtures/mapper/compare_kmapper.py)).
- **Limits:** there is no stability or significance assessment, and small parameter changes
  can split or merge nodes. Features are used as given, so scale them first.

## Landy–Szalay two-point correlation (`numerics landy-szalay`)

Measures how much more often cells lie at a given distance from each other than the points of
a random catalog that samples the same tissue.

- **Estimator:** per distance bin, `ξ = (DD_n − 2 DR_n + RR_n) / RR_n` with
  `DD_n = DD / (n(n−1)/2)`, `DR_n = DR / (n n_R)` and `RR_n = RR / (n_R(n_R−1)/2)`
  (Landy and Szalay 1993). `ξ = 0` under complete spatial randomness.
- **Evidence:** pair counts on 15 patterns are identical to TreeCorr 5.1.4, and `ξ` equals the
  1993 formula exactly. TreeCorr's own `n²/2` normalization differs by up to 0.19 for 38 cells
  ([`compare_treecorr.py`](../tests/fixtures/landy_szalay/compare_treecorr.py)).
- **Limits:** you supply the random catalog. It should sample exactly the observed tissue and
  be several times larger than the cell count. No error bars or significance are reported.

## Structure factor and hyperuniformity (`numerics hyperuniformity`)

Asks whether cells are spread more evenly at large scales than a random arrangement.

- **Structure factor:** `S(k) = |Σ_j e^{−i k·x_j}|² / N` at the allowed wavevectors
  `k = 2π (m_x / L_x, m_y / L_y)` of a rectangle (Hawat et al. 2023). Poisson patterns have
  `S ≈ 1`; hyperuniform patterns have `S → 0` as `|k| → 0`.
- **Indices:** `H = Ŝ(0) / max(S_peak, 1)`, with `Ŝ(0)` the intercept of a line fitted to the
  low-`|k|` bin means, and `α` from a fit of `S ≈ c|k|^α`. Torquato (2018) calls `H ≤ 10⁻³`
  effectively hyperuniform.
- **Evidence:** five spots agree with structure-factor 2.2.1: `S` within 3.5e-13, `H` within
  2.2e-8 and `α` within 3.7e-6, against tolerances of 1e-9, 1e-7 and 1e-5
  ([`compare_structure_factor.py`](../tests/fixtures/hyperuniformity/compare_structure_factor.py)).
- **Limits:** the rectangle must be fully covered by tissue; background reads as large-scale
  fluctuation. `H` and `α` have no uncertainty. Keep bin edges off the wavenumbers `2π|m|/L`.
