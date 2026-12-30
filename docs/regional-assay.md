# Regional assays

[Python](python-backends.md) · [Recipe](../examples/regional-assay.json).
One µm frame per section.

```sh
marklab pathology regional-assay --recipe examples/regional-assay.json --out regional-result.json
```

- `footprints` requires whole point/disk farther than `uncertainty_um` inside polygon.
  With `reference_barcodes` use intersection, flag disagreements.
- `summarize` adds regional sum, median or mean with optional binary `where`.
- `geometry` compares predicted/reference at `tolerance_um`. Masks give Dice,
  IoU and boundary coverage. Fronts give bidirectional coverage. `front_labels`
  gives border-spot AUROC by front distance.
- `evaluate` compares baseline and expanded ridge. `score` compares two frozen
  `score_names`. `fit` produces a portable model for H&E-only `apply`.

## Evaluation

Provide region center, features and numeric outcome or numerator/denominator.
Regions count equally within sections. Pool upstream for cell weighting.

Local differences within section/patient use Spearman and pair concordance.
Patient means use separate out-of-fold Spearman. Gain = expanded − baseline.
Hold out `external_cohort` or leave one patient out. Keep feature extraction,
selection and thresholds independent of held-out patients.

`ci95`/`mean_ci95` resample patients conditional on predictions.
`shift_um` tests displaced regions, matching centres within 1e-6 µm. Geometry and rank agreement alone establish
neither calibration nor diagnostic accuracy.
