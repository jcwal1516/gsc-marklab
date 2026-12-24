# Schürch colorectal CODEX

[Schürch et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479520/) ·
[`CRC_clusters_neighborhoods_markers.csv`](https://data.mendeley.com/datasets/mpjzbtfgfr/1)
(CC BY 4.0) · [TCIA groups](https://www.cancerimagingarchive.net/collection/crc_ffpe-codex_cellneighs/).

## Data

17 Crohn’s-like reaction (CLR), 18 diffuse inflammatory infiltration (DII).
258,385 cells, 140 full 1920×1440 fields (0.377442 µm/pixel).

## Design

Pool four cores/patient across arrays A/B for nine neighborhood fractions
(exclude 4,566 unlabeled cells). Separately compare Moran I and Geary C for compensated
CD3/CD20 on array A (138,567 non-dirt cells, 70 images).

Prespecified radius 100 µm, equal image weights per patient, separate Max-T families,
α=0.05, 19,999 patient permutations. Seed 20261010 vs 20261011 for SciPy `cKDTree`,
`ttest_ind(equal_var=False)` and `permutation_test`.

After failures, split at the 100-million edge limit into two 35-image studies,
average per patient before testing, and keep isolates in two fields via
[`binary_symmetric_including_isolates`](public-api.md#spatial-autocorrelation-weights).

## Results

![Mean share of labeled cells in each of nine neighborhoods. Only CN5, the follicle neighborhood, differs at an adjusted p-value below 0.05.](assets/schurch-neighborhoods.svg)

CN5 follicles averaged 9.68% CLR vs 0.66% DII (9.02 points, Welch 2.94, adjusted
p=0.03305). Lymphoid organization helps define CLR, so this checks a known contrast.
No spatial difference reached 0.05 (closest CD20 Moran I, adjusted p=0.05125).

### Agreement with SciPy

| Quantity | Maximum absolute error | Limit |
|---|---:|---:|
| All 280 slide-marker Moran/Geary values | 2.498e-15 | 1e-10 |
| Patient mean effects (9 neighborhoods; 4 spatial) | 5.551e-17; 2.220e-16 | 1e-12 |
| Welch statistics (9 neighborhoods; 4 spatial) | 1.110e-15; 8.882e-15 | 1e-10 |
| Max-T adjusted p-values (9 neighborhoods; 4 spatial) | 0.0056; 0.0016 | Monte Carlo limit |

For mean p of two independent estimates, allow
`4√(p(1−p)(1/(B1+1)+1/(B2+1)))` plus one step per side (~0.0075 at p=0.035).
On 2026-10-10 this replaced 0.03 to catch decision changes near 0.05.
A-reg001 (`reg001_A`, 1,107 cells) round-tripped exactly through sparse AnnData 0.12.4 H5AD.

## Reproduce

Checkout root, [uv](https://docs.astral.sh/uv/), [client lock](../clients/python/uv.lock).
Download 223 MB plus TCIA annotations outside checkout. Reuse `$study/source` with fresh `--out`.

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

[Script](../examples/public-cohorts/schurch.py) expects `Passed: True` or exits in error.
`summary.json` gives native/reference results, discrepancies and limits in `cohort`
and `multiplex`. Plot `neighborhood-patients.csv` group/endpoint means ×100,
CLR minus DII, and `native.adjusted_p_value`. One radius on image fields establishes
neither whole-slide validity, calibration nor replication of the paper.
