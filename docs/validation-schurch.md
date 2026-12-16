# Schürch colorectal CODEX cohort validation

What fraction of each patient's labeled cells fall in follicle neighborhoods? Do CD3
and CD20 intensities show different spatial patterns between patient groups?

[Schürch and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479520/) classified
17 patients as having a Crohn’s-like reaction (CLR) and 18 as having diffuse inflammatory
infiltration (DII). We used their neighborhood labels and patient groups. Marklab
counts each patient once. The example script checks its estimates against SciPy.

## Data

| Item | Value |
| --- | --- |
| Source | `CRC_clusters_neighborhoods_markers.csv` from the [Schürch et al. Mendeley record](https://data.mendeley.com/datasets/mpjzbtfgfr/1) (CC BY 4.0) and patient groups from the [TCIA collection](https://www.cancerimagingarchive.net/collection/crc_ffpe-codex_cellneighs/) |
| Full table | 258,385 cells, 140 images, four cores per patient on tissue arrays A and B |
| Composition analysis | Nine published neighborhood labels pooled over each patient's four cores. We excluded 4,566 cells without a label. |
| Multiplex analysis | Compensated CD3 and CD20 intensities in 138,567 cells from array A after excluding `dirt` labels (70 images, two per patient) |
| Coordinates | 0.377442 µm per pixel. The analysis window covers the full 1920 × 1440 pixel image field. |

## Design

Before comparing groups, we set a 100 µm radius, weighted images equally within each
patient for the spatial analysis and chose 19,999 whole-patient permutations
(seed 20261010, alpha 0.05). We adjusted for multiple comparisons separately for
the nine neighborhood fractions and the four Moran/Geary endpoints. The reference uses SciPy `cKDTree`,
`ttest_ind(equal_var=False)` and `permutation_test` (seed 20261011).

Two changes followed failed runs and were not prespecified. The 70-image study exceeds the
100-million edge-evaluation limit, so it runs as two 35-image studies that each contain every
patient, averaged per patient before the test. Two fields contain isolated cells, which the
strict binary weights reject, so the weights are
[`binary_symmetric_including_isolates`](public-api.md#spatial-autocorrelation-weights).

## Results

![Mean share of labeled cells in each of nine neighborhoods. Only CN5, the follicle neighborhood, differs at an adjusted p-value below 0.05.](assets/schurch-neighborhoods.svg)

The mean fraction of cells in CN5 was **9.68% in CLR and 0.66% in DII**. The difference
was 9.02 percentage points (Welch statistic 2.94, Max-T adjusted *p* = 0.03305). The
presence of organized lymphoid structures helps define CLR, so this is a known contrast.

For the spatial analysis, we asked whether nearby cells had similar CD3 or CD20
intensities. We used Moran's I and Geary's C to measure that similarity at 100 µm.
None of the four group differences reached the 0.05 threshold after Max-T adjustment.
The closest was CD20 Moran's I (adjusted *p* = 0.05125).

### Agreement with SciPy

| Quantity | Maximum absolute error | Limit |
|---|---:|---:|
| All 280 slide-marker Moran/Geary values | 2.498e-15 | 1e-10 |
| Patient mean effects (9 neighborhoods; 4 spatial) | 5.551e-17; 2.220e-16 | 1e-12 |
| Welch statistics (9 neighborhoods; 4 spatial) | 1.110e-15; 8.882e-15 | 1e-10 |
| Max-T adjusted p-values (9 neighborhoods; 4 spatial) | 0.0056; 0.0016 | Monte Carlo limit |

The Monte Carlo limit is four standard errors of the difference of two independent estimates,
`4 * sqrt(p * (1 - p) * (1/(B1+1) + 1/(B2+1)))`, plus one permutation step per side.
It is about 0.0075 near p = 0.035 and replaced an original fixed 0.03.

The script also round-trips the 1,107 cells of field `A-reg001` through a sparse
AnnData 0.12.4 H5AD and the Marklab adapter, exactly.

## Reproduce

From the repository root, use Rust 1.99.0 and [uv](https://docs.astral.sh/uv/).
The first Python command downloads the public cell table (223 MB) and TCIA annotations.
The second runs Marklab and SciPy with the [locked client environment](../clients/python/uv.lock).
Use a new directory outside the checkout for both the source data and the results.

```bash
cargo +1.99.0 build --release --locked --package marklab --bin marklab
study=$(mktemp -d)
uv run --project clients/python --locked --group test --python 3.12 \
  python examples/public-cohorts/schurch.py --download "$study/source"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --project clients/python --locked --group test --python 3.12 \
  python examples/public-cohorts/schurch.py --source "$study/source" \
  --out "$study/results" --binary target/release/marklab
echo "$study/results/summary.json"
```

Look for `Passed: True`. The [script](../examples/public-cohorts/schurch.py) exits with
an error if the reference checks fail. In `summary.json`, `cohort` contains the nine
neighborhood contrasts and `multiplex` contains the four spatial contrasts. Each row gives
the Marklab result, reference calculation, observed differences and acceptance limits.

To recover the figure, average `value` by `group` and `endpoint` in
`neighborhood-patients.csv` and multiply by 100. The bars show CLR minus DII. The last
column uses `native.adjusted_p_value` for each neighborhood in `summary.json`.
To repeat the analysis, reuse `$study/source` and give `--out` a fresh path.

## Limits

- Numerical agreement on one cohort, at one radius, on image-field windows. It does not
  calibrate the tests, cover whole slides or reproduce the paper's analyses.
- The CN5 difference is consistent with how the CLR group is defined (organized lymphoid
  structures), so it is not an independent discovery.
