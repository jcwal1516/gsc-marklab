# Result format 0.5

`marklab analyze` and `marklab multimodal analyze` write `result.json`.
`marklab prepost` and `marklab multimodal prepost`
accept either that file or its directory and write `prepost.json`.
Other commands have separate formats. Other versions raise `UnsupportedFormatVersion`.
Regenerate from inputs, including 0.2–0.4.

## Document

```json
{
  "format_version": "0.5",
  "provenance": { "program": "marklab", "crate_version": "..." },
  "analysis": { "kind": "marked_pattern", "result": {} }
}
```

`analysis.kind` selects `marked_pattern`, `multimodal`, `marked_prepost` or
`multimodal_prepost`. Both comparisons return `PrePostResult`.

## Rules

Reject unknown fields/vocabulary. Numbers must be finite. Preserve observed zero.
Use `null` for undefined statistics. [Publication rules](../SPEC.md#result-documents).

Section `status` is `available` (has `value`), `disabled` by config, `not_applicable`
to this analysis/mode, or `insufficient_data` (has `reason`).

## Vocabularies

- [Common types](../src/output/result_types/common.rs) define `status_flags` (exact
  variant names) and `interpretation.class` (snake case). Empty flags give `status=ok`,
  any flag gives `status=suppressed`.
- [Marked results](../src/output/result_types/marked.rs) define endpoint names,
  nulls and scale bands. [Registration](../src/output/result_types/multimodal.rs)
  uses `identity`, `rigid` or `affine`.

## Single-section result (`MarkedPatternResult`)

- `qc` fractions divide by all in-mask cells (zero fails). `valid_mask_fraction` counts
  retained cells. File loaders populate `valid_tumor_fraction` and `valid_ihc_fraction`.
  In-memory patterns can omit both. `internal_control_valid_fraction` is null without
  controls. `artifact_excluded_fraction` and `nonviable_excluded_fraction` can overlap.
- `window.analysis_effective_length_um` = `√(4 area_um2/π)` or cell bounding-box diagonal for
  components and unmasked patterns. Multiply by `largest_interpretable_scale_fraction` for
  `spectrum.max_interpretable_scale_um`. Longer wavelengths, covariance bins and residual
  scales remain visible with `inference_eligible=false` and leave inference.
- `spectrum.xi_um` is the wavelength `2π/k` at peak eligible whitened power.
  Edge peaks are window-limited. `xi_resolution` brackets the peak with adjacent
  wavelengths. `xi_stability_interval_um` spans shells at ≥95% peak power and
  has no confidence interpretation.
- `spectrum_null_sensitivity` reports `unstratified` and `stratified` p-values.
  `conclusion` is `confounded_by_spatial_strata` if only the unstratified low-k test
  has p < `family_wise_alpha` and both are evaluable. Alternatives include
  `both_significant`, `no_unstratified_signal`, `degenerate_stratified_null` (all strata
  homogeneous, no spectrum p-value), `not_evaluable`.
- `mark_pair_covariance_curve[].covariance` averages `(m_i−p_hat)(m_j−p_hat)` per bin.
  Positive indicates shared labels. This differs from `g(r)`. Keep `pair_count=0` bins
  with null covariance outside the `mark_pair_covariance` envelope test.
- [Anisotropy, multiscale residuals and energy bands](../SPEC.md#marked-pattern-statistics).
- `component_mode_selection` in `auto` selects
  `both` for multiple components with largest share <80%, else `pooled`. `separate` omits
  pooled inference and `pooled` omits component inference (`not_applicable`).
  Homogeneous strata preclude a component p-value.
- Optional `diagnostics.beta_posterior_groups` gives descriptive labeled fractions overall
  and by quadrant/component with Beta(1,1) prior.
- `WindowOrGriddingArtifactSuspect` flags coarse resolution or >25% relative low-frequency
  power discrepancy in an available [gridding comparison](../SPEC.md#marked-pattern-statistics).
  The threshold is descriptive.

## Multimodal result (`MultimodalResult`)

- Registration failure aborts. The result stores median, p95 and maximum residuals in µm.
- `neighborhood_enrichment[]` counts `observed_edges` between `label_a` and `label_b`.
  `expected_edges` is the shuffle mean. `enrichment_ratio` divides observed by expected.
  `z_score` standardizes against shuffles. Nullable fields explain failures via
  `enrichment_ratio_unavailable_reason` (`zero_expected_edges`) and `z_score_unavailable_reason`
  (`zero_null_variance` or `insufficient_null_samples`). Both allow `non_finite_computation`.
  Upper-tail `p_value` includes the observation. `q_value` uses Benjamini–Hochberg.
- `cross_interaction_curves[].points[].value` counts requested pairs in
  `[r_min_um,r_max_um)`. Retain every bin. No geometric pairs gives null,
  wrong labels only gives zero. ERL supplies bounds and `p_global` over eligible counts.
- Abnormal-cell DBSCAN territories with `radius_um` below `registration.usable_min_distance_um`
  (p95 residual × `claim_distance_multiplier`) get `below_registration_resolution` in
  `territory_profiles[]`.

## Comparison (`PrePostResult`)

`PrePostNotAnatomicallyComparable` in `status_flags` makes differences diagnostic only.
Require matching protein, case-insensitive pre/post timepoints and equal `case_id` unless
`--patient-id` supplies `declared_patient_id`.

[Deltas and curve comparisons](../src/output/result_types/prepost.rs) require compatible inputs.
Curves require
`|a−b| ≤ 1e-12 + 1e-12 max(|a|,|b|)` for corresponding distance-axis values. A mismatch yields
`insufficient_data` and null statistic instead of `available`.

- `pooled_bin_permutation` shuffles bin summaries, not cells, giving `pooled_bin_p_value`.
- `descriptive_margin` sets `within_margin` when `max_abs_standardized_difference ≤ margin`.
  Both fields are null without a margin. No p-value or equivalence test.
- `unavailable` means a missing curve, mismatched axis or failed computation (`unavailable_reason`).
