# Regional assays and H&E fingerprints

Use `marklab pathology regional-assay` to match measurements to the tissue an assay sampled, compare independently supplied geometry, or test whether regional image features predict a measured phenotype in held-out patients. The command uses Marklab's existing [Python backend environment](python-backends.md). Feature columns, tissue compartments and assay units are study inputs. Results have the Research evidence tier. Every ID, barcode, coordinate frame, cohort, feature name and column name must be nonempty, at most 255 UTF-8 bytes, without surrounding whitespace, and free of control characters; an invalid one is rejected, never trimmed or truncated. Assay descriptions, `support` and measurement names are free text of up to 512 characters.

The [complete synthetic example](../examples/regional-assay.json) runs a baseline and an expanded model on five patients. Run it from the checkout with a new destination filename.

```sh
marklab pathology regional-assay --recipe examples/regional-assay.json --out regional-result.json
```

## Match a physical assay footprint

Run one `footprints` or `summarize` recipe per registered section. Supply observation IDs and coordinates in one physical frame, in micrometres. The caller registers images upstream. Reused Visium barcodes must be qualified by section when combining outputs. Use the actual captured material as the region, including disconnected pieces and holes. Point observations use their centres. For circular spots, supply each observation’s `radius_um`. The complete disk plus the declared registration margin must fit inside a polygon to enter its summary. Disks touching or crossing its outer boundary or a hole are reported separately. Fractional coverage by existing architecture classes is available in [pathology architecture](pathology-architecture.md).

```json
{
  "operation": "summarize",
  "frame": "case7-block2-section3-um",
  "uncertainty_um": 2,
  "observations": [
    {"id":"a","xy_um":[10,10],"values":{"elongation":0.4,"epithelial":1}},
    {"id":"b","xy_um":[24,16],"values":{"elongation":0.6,"epithelial":1}}
  ],
  "regions": [
    {"id":"capture1","polygon":{"type":"Polygon","coordinates":[[[0,0],[30,0],[30,30],[0,30],[0,0]]]}}
  ],
  "measurements": [
    {"name":"epithelial shape","column":"elongation","statistic":"median","where":"epithelial"}
  ]
}
```

For barcode support, replace `polygon` with `"barcodes":["a","b"]`. Optionally add `"reference_barcodes":["b"]` from a second source. Only concordant members enter the summary. Each output region reports admitted IDs, disputed IDs and points in the polygon boundary uncertainty band. Increasing `uncertainty_um` widens the band on both sides of the boundary. Even at zero, a point exactly on the boundary has ambiguous membership. Barcode matching uses exact IDs. Coordinates may be `null` for a barcode-only study. Unknown barcodes and duplicate assignments by one source raise an error. Declare the observed universe before comparing two maps.

Each `sum`, `median` or `mean` reports its own support count. Set `where` to a zero/one column or to `null` for an unconditional summary. A missing measurement or missing inclusion flag contributes no observation to the gated statistic. An empty summary returns a null value and zero support. For membership alone use `footprints` and omit both `measurements` and the observations' `values`. For an independent wet-lab measurement, join its assay ID to the admitted region. For a fraction, retain the observed numerator and denominator.

## Compare geometry with an independent reference

A `geometry` recipe takes `frame`, `tolerance_um`, `kind`, `predicted` and `reference`. For `kind:"mask"` supply Polygon or MultiPolygon GeoJSON. Results include Dice, intersection over union, areas and directional boundary coverage. For `kind:"front"` supply LineString or MultiLineString GeoJSON. Each directional coverage is the fraction of that trace's length within the tolerance of the other trace. Report both directions. Unmatched branches of a predicted front and missed portions of a reference have different meanings.

When the reference consists of labelled spots, use `kind:"front_labels"` and replace the two geometries with `locations`, each containing `distance_um` and a Boolean `is_border`. Reuse signed distances from the architecture output. The command ranks negative absolute distances, counts AUROC ties at half credit and reports the proportion of each labelled group within tolerance. A reference with only one class yields an unavailable AUROC. Preserve patient identities for cohort-level inference. A border spot, a protein-derived territorial outline and a pathologist-traced front answer distinct validation questions.

## Evaluate a regional fingerprint

Use the field names in the complete example. Each section identifies its patient, block, section, cohort, coordinate frame and registration uncertainty. Use `null` for unknown uncertainty. Each region supplies a local ID, a globally unique physical assay observation ID, features in the order `baseline + added`, its centre in micrometres (or `null` when no displacement is requested), and a measurement. Use a finite number for a continuous outcome, or integer `numerator` and positive `denominator` for a fraction. Technical repeats of a single assay observation must be combined upstream. A patient must belong to one cohort. The caller supplies stable patient IDs across sources.

- **Local prediction.** The ridge model learns feature and target differences within the declared unit. With `within:"section"`, patients, their sections and their regions within a section receive equal weight at each level. With `within:"patient"`, each patient has equal total weight and its regions receive equal weight. Training folds determine the feature scales. A feature whose weighted spread in a fit is at most `1e-12 × max |x|`, with `max |x|` its largest absolute training value, is inactive there, whatever its unit: it standardizes to zero and gets a zero coefficient, and a fit or block with no active feature, such as a baseline constant within every unit, is allowed. Results list these under `inactive_features` by fit (`local_baseline`, `local_full`, `between_baseline`, `between_full`) and block (`baseline`, `added`); an evaluation gives one entry per fold that has any, with its `held_out_patients`, and the key is absent when there are none. The ridge penalty is fixed by the recipe. The local prediction is a ranking score.
- **Between-patient prediction.** A separate ridge fit learns from patient means with equal weight for sections, then equal weight per patient. The regional fractions in this estimand have equal weight within section. Pool counts upstream if the desired patient target is a cell-weighted fraction. The reported statistic is Spearman correlation of out-of-fold patient predictions with patient measurements.
- **Folds.** A null `external_cohort` selects leave-one-patient-out evaluation. A named cohort is held out in full, and all other patients form the training set. Baseline and expanded models see the same eligible regions. Keep learned feature extraction, assay thresholds and feature selection independent of held-out patients.
- **Metrics.** Local Spearman and pairwise concordance are computed within the requested unit. Concordance excludes true ties and gives half credit to tied predictions. Constant outcomes have unavailable local ranks. When sections are used their eligible scores are averaged within patient. The `gain` is paired on units where both scores exist. Each summary reports the patient median (`estimate`), mean and available patient count. The two 95% percentile intervals (`ci95`, `mean_ci95`) resample patients and condition on the fitted predictions. A bootstrap count of zero disables intervals.
- **Displacement control.** A positive `shift_um` pairs observed region centres at exactly that separation along +x or +y in the same section, on common support without wrapping or nearest-neighbour substitution. The predicted score stays fixed. The reference comes from the actual or displaced region. Directions with fewer than `min_shift_pairs` are unavailable. Known registration uncertainty must be less than half the displacement. For irregular captures without meaningful translation set `shift_um` to `null`.

## Apply a frozen model to H&E alone

Change the evaluation recipe's operation to `fit` to obtain a portable `model`. With a named external cohort, the fit excludes those patients. With a null external cohort, it uses all supplied patients. In an `apply` recipe, provide that model, the ordered feature names in `features`, a description of the new H&E `support`, and ordinary `sections`. The region rows for application contain only `id`, `center_um` and `features`. Both regional ranking scores and patient-level predictions are returned. Define inference eligibility using H&E-observable quantities. Differences in pixel calibration, compartment identification and acquisition can affect transfer.

For an already frozen score from any model, use `operation:"score"` with `assay`, `support`, `within`, `shift_um`, `min_shift_pairs`, `seed`, `bootstrap`, `sections`, and two ordered `score_names`. Use the baseline and expanded scores as the two region features. This computes the same local rank comparisons without fitting. Its between-patient readout compares patient averages of the supplied scores to patient averages of the measurements.

The CLI sends the recipe to the worker together with the backend it expects: SciPy at its pinned version, Python 3.12 and the digests of the environment lock and worker sources described in [Python backends](python-backends.md#worker-identity). The worker refuses to run with any other Python, NumPy, SciPy or Shapely version or with different worker sources. Every result records that `backend` block and `request_sha256`, the SHA-256 of the exact request bytes, and the CLI checks both before writing the result.

The CLI admits recipes and worker responses up to 16 MiB and publishes to a new result file. An evaluation accepts up to 50,000 regions, 2,000 patients and 64 combined features, subject to the fold-work budget. Split support preparation by physical section. A labelled geometry check or an external rank correlation alone cannot establish assay calibration or diagnostic accuracy.
