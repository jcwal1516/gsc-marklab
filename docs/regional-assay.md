# Regional assays and H&E fingerprints

`marklab pathology regional-assay` matches measurements to the tissue an assay sampled,
compares a predicted mask or front with a reference, and tests whether regional image features
predict a phenotype in held-out patients. It needs the [Python backend](python-backends.md).

```sh
marklab pathology regional-assay --recipe examples/regional-assay.json --out regional-result.json
```

Coordinates are micrometers in one frame per section. The recipe's `operation` selects the work:

| Operation | What it does |
| --- | --- |
| `footprints` | Assigns observations to regions. A polygon region admits a point, or a whole disk of `radius_um`, that lies more than `uncertainty_um` inside it. A barcode region lists `barcodes`; with `reference_barcodes`, only IDs in both lists are members and the rest are disputed. |
| `summarize` | The same, plus a `sum`, `median` or `mean` of a column per region, optionally restricted by a zero/one `where` column. |
| `geometry` | Compares `predicted` with `reference` within `tolerance_um`. `kind:"mask"` gives Dice, intersection over union and boundary coverage. `kind:"front"` gives the fraction of each trace within tolerance of the other. `kind:"front_labels"` gives the AUROC of front distance against labeled border spots. |
| `evaluate` | Compares a `baseline` and an expanded (`baseline + added`) ridge model on held-out patients. |
| `fit`, `apply` | Fits a portable `model`, then applies it to H&E features alone. |
| `score` | Makes the same comparison for two already frozen scores (`score_names`), without fitting. |

## Evaluation

Use the field names in the [synthetic example](../examples/regional-assay.json). Each region
gives its features, its center and a measurement: a number, or a `numerator` and `denominator`.

- **Local prediction.** A ridge model of differences within `within` (`"section"` or
  `"patient"`): Spearman correlation and pairwise concordance. `gain` is expanded minus baseline.
- **Between-patient prediction.** A separate ridge fit on patient means: Spearman correlation
  of out-of-fold predictions with patient measurements.
- **Folds.** A null `external_cohort` means leave-one-patient-out; a named cohort is held out.
- **Intervals.** `ci95` and `mean_ci95` resample patients, given the fitted predictions.
- **Displacement control.** `shift_um` scores each prediction against the region that far away.

## Limits

- Research tier ([capabilities](capabilities.md#command-maturity)). A labeled geometry check or
  an external rank correlation alone cannot establish assay calibration or diagnostic accuracy.
- Local and between-patient predictions are different estimands. Regional fractions weigh
  regions equally within a section; pool counts upstream for a cell-weighted patient fraction.
- Keep feature extraction, thresholds and feature selection independent of held-out patients.
