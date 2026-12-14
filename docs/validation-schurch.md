# Schürch colorectal CODEX cohort validation

Marklab's patient-level Max-T test and its multiplex Moran/Geary workflow were run on 35 real
patients (17 CLR, 18 DII) and compared with independent SciPy calculations.

## Data

| Item | Value |
| --- | --- |
| Source | `CRC_clusters_neighborhoods_markers.csv` from the [Schürch et al. Mendeley record](https://data.mendeley.com/datasets/mpjzbtfgfr/1) (CC BY 4.0); patient groups from the [TCIA collection](https://www.cancerimagingarchive.net/collection/crc_ffpe-codex_cellneighs/) |
| Full table | 258,385 cells, 140 images, four cores per patient on tissue arrays A and B |
| Composition analysis | the nine published neighborhood labels, pooled over each patient's four cores; 4,566 cells without a label excluded |
| Multiplex analysis | non-`dirt` cells of array A: 138,567 cells, 70 images, two per patient; compensated CD3 and CD20 |
| Coordinates | 0.377442 µm per pixel; the window is the 1920 × 1440 pixel image field, not a tissue outline |

## Design

Fixed before comparing groups: 100 µm radius, equal-image means within patients, 19,999
whole-patient permutations, seed 20261010, alpha 0.05, and two Max-T families (nine
neighborhood fractions; four Moran/Geary endpoints). The reference uses SciPy `cKDTree`,
`ttest_ind(equal_var=False)` and `permutation_test` (seed 20261011).

Two changes followed failed runs and were not prespecified. The 70-image study exceeds the
100-million edge-evaluation limit, so it runs as two 35-image studies that each contain every
patient, averaged per patient before the test. Two fields contain isolated cells, which the
strict binary weights reject, so the weights are
[`binary_symmetric_including_isolates`](public-api.md#spatial-autocorrelation-weights).

## Results

| Quantity | Maximum absolute error | Limit |
|---|---:|---:|
| All 280 slide-marker Moran/Geary values | 2.498e-15 | 1e-10 |
| Patient mean effects (9 neighborhoods; 4 spatial) | 5.551e-17; 2.220e-16 | 1e-12 |
| Welch statistics (9 neighborhoods; 4 spatial) | 1.110e-15; 8.882e-15 | 1e-10 |
| Max-T adjusted p-values (9 neighborhoods; 4 spatial) | 0.0056; 0.0016 | Monte Carlo limit |

The Monte Carlo limit is four standard errors of the difference of two independent estimates,
`4 * sqrt(p * (1 - p) * (1/(B1+1) + 1/(B2+1)))`, plus one permutation step per side: about
0.0075 near p = 0.035. It replaced an original fixed 0.03.

The follicle neighborhood CN5 differs between groups (CLR minus DII fraction 0.0902, Welch
2.94, adjusted p = 0.03305). No other neighborhood and no spatial endpoint rejects at 0.05;
CD20 Moran's I is closest at p = 0.05125. The script also round-trips the 1,107 cells of field
`A-reg001` through a sparse AnnData 0.12.4 H5AD and the Marklab adapter, exactly.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 target/client-venv/bin/python \
  examples/public-cohorts/schurch.py --source <source-dir> --out <output-dir>
```

Run it with `--download <new-dir>` first. It used Python 3.12, NumPy 2.5.2 and SciPy 1.18.1.

## Limits

- Numerical agreement on one cohort, at one radius, on image-field windows. It does not
  calibrate the tests, cover whole slides or reproduce the paper's analyses.
- The CN5 difference is consistent with how the CLR group is defined (organized lymphoid
  structures), so it is not an independent discovery.
