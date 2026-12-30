# Point-pattern structure descriptors

Research, one tissue window, no patient inference. Use `marklab::structure`
(`marklab::marks` for mutual information). Strict JSON v1, e.g.
`marklab.morisita_dispersion_request`. All `numerics` commands use these flags.

```sh
marklab numerics morisita-dispersion --input request.json --out result.json
```

[CODEX comparisons](#codex-reference-checks)

## H&E hematoxylin Euler-curve example

[Python setup](python-backends.md). Euler number = connected components minus holes
at each OD threshold ([Dłotko and Gurnari 2023](https://doi.org/10.1093/gigascience/giad094)).

```sh
"$MARKLAB_PYTHON" examples/he_euler_curve.py --tile tile.tif \
  --hematoxylin-vector 0.650 0.704 0.286 --eosin-vector 0.072 0.990 0.105 \
  --white-rgb 255 255 255 --foreground-connectivity 4 \
  --threshold 0.4 --threshold 0.7 --threshold 1.0 --out hematoxylin-euler-curve.csv
```

CSV includes pixel counts. Optional `--support mask.png` restricts foreground.
Calibrate stain vectors and match resolutions and thresholds. PUMA melanoma ROI 008
(1,024², four-connectivity) gives 904, 650, 362.

## Morisita quadrat dispersion (`numerics morisita-dispersion`)

Fix width and origin. Count `[x,x+w) × [y,y+w)` only for full-area clipped squares.
Report excluded cells separately. With q quadrats, N=Σnᵢ,
`I=q Σnᵢ(nᵢ−1)/(N(N−1))`. Random ≈1, clumped >1, regular <1.
Independent Poisson counts give upper-tail χ² statistic `I(N−1)+q−N` on q−1 df.
Smith-Gill standardization can be unavailable.
[vegan](../tests/fixtures/morisita/compare_vegan.R) tested 3 types × 10 spots, 100 µm.
Exact counts, index tolerance 1e-12.

## Ordinary kriging (`numerics ordinary-kriging`)

Supply a stationary isotropic variogram and assume constant mean. Neither is tested.
For nugget b, partial sill c, range a, `γ(0)=0`. At positive lags use one of these models.

- Exponential `b+c(1−exp(−h/a))`, Gaussian `b+c(1−exp(−h²/a²))`.
- Spherical `b+c(1.5h/a−0.5(h/a)³)` through a, then `b+c`.

Take nearest in-radius cells up to `maximum_neighbors` (ties in input order).
Below `minimum_neighbors` no prediction. Solve `[Γ 1; 1ᵀ 0][λ; μ]=[γ₀; 1]`.
Variance `Σλᵢγ₀ᵢ+μ` includes nugget. Hold out each occupied square (declared width
and origin). Report RMSE, mean error, mean and mean square (target 1) of
`(z−ẑ)/σ`, and `ẑ±1.959964σ` coverage (target 0.95).
[Reference](../tests/fixtures/kriging/compare_skgstat.py) used log1p CD45, reg001_A.

## Bond-orientational order (`numerics bond-orientational-order`)

`ψ_k(i)=Σ_j exp(ikφ_ij)/n_i`, angles from +x. Phase gives orientation.
Magnitude near 0 suggests disorder, 1 indicates `2π/k` repetition (hexagonal at k=6).
Require neighbors and clearance ≥ search radius or farthest selected distance
for nearest-count mode. Flag cutoff ties and resolve by input order.
Sensitive to segmentation and cell size. No null test.
[freud](../tests/fixtures/bond_order/compare_freud.py) used 734 tumor cells across three spots.
Using its neighbor lists in double precision passed. Single precision failed 5/6 cases.

## Box-counting dimension and lacunarity (`numerics lacunarity-fractal-dimension`)

Supply binary rows and pixel size. Crop to tissue, all pixels count.
Empty masks give neither statistic.

- Tile from top left at increasing sizes s, including partial right/bottom boxes.
  Dimension = negative OLS slope of ln occupied count on ln s. Report intercept and R².
  Scale-dependent, no uncertainty or proof of fractality.
- Slide full s×s boxes over foreground mass M. `Λ=E[M²]/E[M]²`
  (Allain and Cloitre 1991). Uniform gives 1, gaps increase it.
  [R reference](../tests/fixtures/lacunarity/compare_lacunaritycovariance.R) covered
  four types × ten spots. Tolerance 1e-12 for lacunarity, 1e-10 for dimension, intercept and R².

## Mutual information between two marks (`numerics mutual-information`)

KSG algorithm 1 (Kraskov–Stögbauer–Grassberger), population-SD scaling, unclipped nats.
Bias near independence can give negative estimates. k identical joint neighbors
invalidate estimation. Restrict zero-inflated intensities to positive cells.

`variogram_matching` preserves second-mark values and approximates the semivariogram
(Viladomat 2014, Burt 2020). `block_permutation` shuffles within squares.
One block gives ordinary permutation. Residual autocorrelation inflates rejection.
`p=(1+#{null≥estimate})/(draws+1)`.
[Independent autocorrelated Gaussian fields](../tests/fixtures/mutual_information/compare_sklearn.py)
on one spot gave 0.040–0.065 rejection vs up to 0.89 with ordinary permutation (nominal 0.05).

## Mapper graph of cell features (`numerics mapper-graph`)

Scale features first. Split lens into n bins of width b. Center closed intervals
of half-width `b/(2(1−p))` for overlap p. Within each, connect cells up to the
Euclidean threshold. Components become nodes in first-cell order. Join nodes
meeting the shared-cell minimum (Singh, Mémoli and Carlsson 2007).
Small parameter changes can split/merge nodes. No stability or significance test.
[KeplerMapper](../tests/fixtures/mapper/compare_kmapper.py) covered three spots × two lenses
× two covers, `DBSCAN(eps=1.5, min_samples=1)`.

## Landy–Szalay two-point correlation (`numerics landy-szalay`)

Supply several times as many random points as cells over identical tissue.
Count unordered pairs in `[e_b,e_{b+1})`. Normalize DD, DR, RR by `n(n−1)/2`,
`n n_R`, `n_R(n_R−1)/2` respectively. `ξ=(DD−2DR+RR)/RR` (1993).
CSR reference 0. No estimate without RR. Bins correlate and Poisson errors
understate clustered variance. No uncertainty reported.
[TreeCorr](../tests/fixtures/landy_szalay/compare_treecorr.py) matches counts,
but its `n²/2` normalization differs by up to 0.19 for 38 cells. Marklab matches
the original formula exactly.

## Structure factor and hyperuniformity (`numerics hyperuniformity`)

Require a fully observed rectangle. Background mimics long-range fluctuations.
`S(k)=|Σ_j exp(−ik·x_j)|²/N` at `k=2π(m_x/L_x,m_y/L_y)`, m≠0,
`|m_a|≤⌊k_max L_a/2π⌋` (Hawat 2023). Poisson expectation 1.
Hyperuniform patterns approach 0 at low |k|. Keep `[e_b,e_{b+1})` edges off
allowed wavenumbers. Report mean S and population SD/√count.

Fit nonempty bins centered below `fit_wavenumber_stop` by least squares.
`H=Ŝ(0)/max(S_peak,1)` uses linear intercept and first strict local maximum
≥1 over all nonempty bins (fallback 1). `H≤10⁻³` indicates effective
hyperuniformity (Torquato 2018). Fit `S≈c|k|^α` over `α∈[−10,10]`.
Neither index has uncertainty. [Reference tolerances](../tests/fixtures/hyperuniformity/compare_structure_factor.py)
for S, H, α are 1e-9, 1e-7, 1e-5.

## CODEX reference checks

[Schürch cells](validation-schurch.md#data) (CC BY 4.0). Fixture headers specify tolerances.

| CODEX descriptor | Reference | Maximum error or agreement |
|---|---|---|
| Hyperuniformity | structure-factor 2.2.1 | Five squares, S 3.5e-13, H 2.2e-8, α 3.7e-6 |
| Lacunarity, box dimension | lacunaritycovariance 1.1-9 (gblemp), R | 40 masks, 8.3e-13 and 1.1e-15 |
| Landy–Szalay | TreeCorr 5.1.4 | Exact counts on 15 patterns |
| Morisita | vegan 2.7-6 | 30 cases, I 2.0e-16, p 5.8e-15 |
| Kriging | SciKit-GStat 1.0.23 | 600 cells, predictions 4.2e-14, variances 4.9e-15, tolerance 1e-8 |
| Mapper | KeplerMapper 2.1.0 | 12 identical graphs |
| Bond order | freud 3.6.1 | ψ₆ double 2.2e-16, single 7.0e-4 |
| Mutual information | scikit-learn 1.9.1 | 59/60 ≤3.6e-14, tie 1.07e-5 |
