# Jackson breast-cancer IMC

[Basel `sce_basel.rds`](https://zenodo.org/records/20621983) (`imcdatasets`,
CC BY 4.0), [Jackson, Fischer et al. 2020](https://doi.org/10.1038/s41586-019-1876-x).
One tumor image per patient (72 ER+, 28 ER−). All 285,851 cells have published metaclusters.

## Design

Prespecified ER+ vs ER− fractions of annotated cells in immune, endothelial and
stromal metaclusters 1–13. Exclude tumor 14–27 (receptor-defined).
Two-sided single-step `marklab cohort max-t` vs independent NumPy Welch Max-T,
19,999 patient permutations, seeds 20261010/20261011, family α=0.05.

## Results

| Quantity | Maximum absolute difference | Limit |
|---|---:|---:|
| Group mean effect | 8.33e-17 | 1e-12 |
| Welch statistic | 3.55e-15 | 1e-10 |
| Max-T adjusted p-value | 0.0026 | [Monte Carlo limit](validation-schurch.md#agreement-with-scipy); largest ratio 0.30 |

Neither implementation rejects. Minimum adjusted p=0.88170 (cluster 7).
Critical values 3.036 vs 3.038. The paper found similar non-tumor densities
across subtypes but did not test this contrast.

## Reproduce

```bash
python3 examples/public-cohorts/jackson.py --output <output-dir> --marklab target/debug/marklab
```

`--source <previous-output-dir>` reuses RDS. R 4.5.2, Python/NumPy
3.14/2.4.4 and 3.12.9/2.5.2 gave identical values.
Curated 100 of 281 patients. No covariates, spatial or within-patient tests.
