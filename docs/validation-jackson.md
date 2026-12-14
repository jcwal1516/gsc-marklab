# Jackson breast-cancer cohort validation

Marklab's two-group patient-level Max-T test (`marklab cohort max-t`) was run on 100 real
imaging mass cytometry patients and compared with an independent NumPy implementation.

## Data

| Item | Value |
| --- | --- |
| Source | the Basel `SingleCellExperiment` of Jackson, Fischer et al. (2020), [*The single-cell pathology landscape of breast cancer*](https://doi.org/10.1038/s41586-019-1876-x), published by `imcdatasets` as [`sce_basel.rds`](https://zenodo.org/records/20621983) (CC BY 4.0) |
| Patients | 100, one tumor image each; 72 ER-positive and 28 ER-negative |
| Cells | 285,851, all with a published metacluster |

## Design

Fixed before examining group differences, for ER-positive against ER-negative patients:

- **Endpoints.** Each patient's fraction of annotated cells in each of metaclusters 1 to 13
  (immune, endothelial, stromal). Tumor metaclusters 14 to 27 are left out because their
  definitions include hormone-receptor expression.
- **Test.** Two-sided single-step Max-T over the 13 endpoints, 19,999 whole-patient
  permutations, seed 20261010, family-wise alpha 0.05.
- **Reference.** NumPy Welch statistic and single-step Max-T, 19,999 permutations, seed 20261011.

## Results

| Quantity | Maximum absolute difference | Limit |
|---|---:|---:|
| Group mean effect | 8.33e-17 | 1e-12 |
| Welch statistic | 3.55e-15 | 1e-10 |
| Max-T adjusted p-value | 0.0026 | [Monte Carlo limit](validation-schurch.md#results); largest ratio 0.30 |

No endpoint rejects at 0.05 in either implementation. The smallest adjusted p-value is 0.88170
(metacluster 7), and the critical values are 3.036 (Marklab) and 3.038 (reference). The source
paper reports similar densities of these non-tumor populations across clinical subtypes.

## Reproduce

```bash
python3 examples/public-cohorts/jackson.py --output <output-dir> --marklab target/debug/marklab
```

Pass `--source <previous-output-dir>` to reuse a downloaded RDS. The run used R 4.5.2, Python
3.14 and NumPy 2.4.4; a rerun with Python 3.12.9 and NumPy 2.5.2 gave identical values.

## Limits

- Cell-type fractions from one image per patient: nothing spatial or within-patient is tested.
- A 100-patient curated subset of the 281-patient Basel cohort, with no covariate adjustment.
- The paper did not test this contrast, so this is not a replication of a published table.
