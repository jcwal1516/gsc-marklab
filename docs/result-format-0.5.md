# Result format 0.5

Format 0.5 is the `result.json` written by `marklab analyze`, `marklab multimodal analyze` and
their pre/post comparisons. Other commands write their own versioned documents. Marklab reads
only 0.5; regenerate older results from the original inputs.

## Document

```json
{
  "format_version": "0.5",
  "provenance": { "program": "marklab", "crate_version": "..." },
  "analysis": { "kind": "marked_pattern", "result": {} }
}
```

| `kind` | Written by | `result` |
| --- | --- | --- |
| `marked_pattern` | `marklab analyze` | `MarkedPatternResult` |
| `multimodal` | `marklab multimodal analyze` | `MultimodalResult` |
| `marked_prepost` | `marklab prepost` | `PrePostResult` for two single-section results |
| `multimodal_prepost` | `marklab multimodal prepost` | `PrePostResult` for two multimodal results |

Comparison commands write `prepost.json`. They accept a result file or a directory holding
`result.json`.

## Rules

- Every number is finite. A statistic that cannot be calculated is `null`, usually with a reason
  field beside it. An observed zero is `0`.
- A document with an unknown field or an unknown vocabulary value is rejected.
- A failed computation writes no document.

Each optional measurement ("section" below) is an object with a `status`:

| `status` | Meaning |
| --- | --- |
| `available` | Computed; the measurement is in `value` |
| `disabled` | Turned off in the configuration |
| `not_applicable` | Does not apply to this analysis or component mode |
| `insufficient_data` | A requirement was not met; `reason` says which |

## Vocabularies

| Field | Values |
| --- | --- |
| `status` | `ok` when `status_flags` is empty, otherwise `suppressed` |
| `status_flags` | `UnderpoweredTooFewCells`, `UnderpoweredTooFewMarked`, `UnderpoweredTooFewUnmarked`, `UnderpoweredAreaTooSmall`, `UnderpoweredTooFewKShells`, `InvalidIhcMask`, `InternalControlFailureOverlap`, `StainGradientSuspect`, `MaskFragmentationSuspect`, `WindowOrGriddingArtifactSuspect`, `SensitivityUnstable`, `ConfoundedBySpatialStrata`, `DegenerateSpatialStrataNull`, `PrePostNotAnatomicallyComparable`, `SuppressedBiologicInterpretation` |
| `interpretation.class` | `multimodal_summary`, `separate_components`, `suppressed_qc_artifact`, `suppressed`, `insufficient_data`, `coarse_excess`, `low_frequency_suppression`, `random_like` |
| `primary_endpoint.name` | `low_k_excess`, `component_low_k_excess` |
| `primary_endpoint.null` | `fixed_position_random_labeling`, `stratified_fixed_position_random_labeling`, `component_specific_fixed_position_random_labeling` |
| `scale_energy_curve[].band` | `local_difference`, `residual`, `block_mean` |
| `registration.transform_type` | `identity`, `rigid`, `affine` |

## Single-section result (`MarkedPatternResult`)

| Field | Type | Meaning |
| --- | --- | --- |
| `case_id`, `timepoint`, `protein`, `mark_label` | string | What was analyzed |
| `n_cells`, `n_marked`, `p_hat` | integer, integer, number | Cells, labeled cells and labeled fraction |
| `window.analysis_effective_length_um` | number | Size of the analyzed region: `sqrt(4 * area_um2 / pi)` for a masked section; the bounding-box diagonal of the cells for a component or a pattern with no mask size |
| `qc.valid_mask_fraction` | number | Share of in-mask cells kept after all filters |
| `qc.valid_tumor_fraction`, `qc.valid_ihc_fraction`, `qc.internal_control_valid_fraction` | number or `null` | Share of in-mask cells in each valid state; `null` when the input lacks the column |
| `qc.artifact_excluded_fraction`, `qc.nonviable_excluded_fraction` | number or `null` | Share of in-mask cells with each exclusion flag; a cell with both counts in both |
| `primary_endpoint` | object | `name`, `value`, `p_value` and the `null` model |
| `spectrum.max_interpretable_scale_um` | number | `largest_interpretable_scale_fraction * analysis_effective_length_um` |
| `spectrum.xi_um` | number or `null` | `2π / k` of the eligible shell with the largest whitened power |
| `spectrum.xi_resolution.peak_shell` | enum | Where that shell sits among the eligible shells: `interior`, `lowest_k`, `highest_k` or `only_shell` |
| `spectrum.xi_resolution.lower_um`, `upper_um` | number, optional | `2π / k` of the neighboring eligible shells at higher and lower `k` |
| `spectrum.xi_stability_interval_um` | pair or `null` | Span of the eligible shells with whitened power at least 95% of the peak |
| `spectrum_curve[]` | list | Per shell: `k`, `observed_power`, `median_permutation_power`, `whitened_power`, `inference_eligible`, envelope bounds |
| `spectrum_null_sensitivity` | section | With stratified permutation: `unstratified` and `stratified` p-values and a `conclusion` |
| `mark_pair_covariance_curve[].covariance` | number or `null` | Mean of `(m_i - p_hat) * (m_j - p_hat)` over the cell pairs in the distance bin; `null` when `pair_count` is 0 |
| `mark_pair_covariance` | section | Global envelope test over that curve |
| `anisotropy` | section | `index`, `theta_deg`, `p_value` |
| `multiscale_residual` | section | Heuristic scores `local_difference_energy_fraction`, `residual_energy_fraction`, `block_mean_variance_fraction`, `block_mean_to_local_difference_ratio`; `territory_count`; two p-value sections |
| `scale_energy`, `scale_energy_curve[]` | section, list | Energy per scale band, with permutation envelopes |
| `residual_territories[]` | section | Regions with an excess of labeled cells: center, `radius_um`, `analysis_scale_um`, `residual_score`, `supporting_marked_cells` |
| `component_mode_selection` | object | `requested`, `selected` (`pooled`, `separate` or `both`) and `reason` |
| `component_results[]` | section | Per-component endpoint, `p_global`, `xi_um`, `xi_resolution`, `alpha` |
| `diagnostics.beta_posterior_groups` | object, optional | Labeled fraction overall and per component or coordinate quadrant, each with a `Beta(1, 1)` prior. Descriptive only. |
| `interpretation` | object | `class` and `text` |

- **Censored `xi_um`.** At `lowest_k` the peak is at the largest scale the window resolves, so
  the correlation length may be longer than `xi_um`. Comparing such values across windows of
  different sizes compares the windows. `highest_k` is the same limit at short scales.
- **Mark-pair covariance** is positive when cells that far apart tend to share the label. It is
  not the pair correlation function `g(r)`. Empty bins stay in the curve and are left out of the
  envelope test.
- **`spectrum_null_sensitivity.conclusion`** is `confounded_by_spatial_strata` only when the
  signal is significant without strata and evaluable but not significant within them. The other
  values are `both_significant`, `no_unstratified_signal`, `degenerate_stratified_null` (every
  stratum has one label value) and `not_evaluable`.
- **Component modes.** `auto` selects `both` when there are several components and the largest
  holds less than 80% of the cells, otherwise `pooled`. In `separate` mode the pooled
  measurements are `not_applicable`; in `pooled` mode `component_results` is.
- **`WindowOrGriddingArtifactSuspect`** is set by the gridding check, a Hann-tapered raster
  periodogram: the grid is too coarse, or its low-frequency power differs by more than 25% from
  the direct sum over cell coordinates. This is a rough guide, not an agreement test.

## Multimodal result (`MultimodalResult`)

| Field | Type | Meaning |
| --- | --- | --- |
| `registration` | section | `transform_type`, `landmark_count` and residuals in µm. A failed registration fails the run. |
| `fused_cell_summary` | section | Counts of H&E, IHC and fused (matched) cells |
| `neighborhood_enrichment[].observed_edges` | integer | Neighbor links between `label_a` and `label_b` |
| `neighborhood_enrichment[].expected_edges` | number | Mean number of links over label shuffles |
| `neighborhood_enrichment[].enrichment_ratio` | number or `null` | `observed_edges / expected_edges` |
| `neighborhood_enrichment[].enrichment_ratio_unavailable_reason` | optional | `zero_expected_edges` or `non_finite_computation` |
| `neighborhood_enrichment[].z_score` | number or `null` | Standardized distance from the shuffled mean |
| `neighborhood_enrichment[].z_score_unavailable_reason` | optional | `zero_null_variance`, `insufficient_null_samples` or `non_finite_computation` |
| `neighborhood_enrichment[].p_value` | number or `null` | One-sided permutation p-value for more links than chance; the observed value counts as one permutation |
| `neighborhood_enrichment[].q_value` | number or `null` | Benjamini–Hochberg adjusted p-value |
| `cross_interaction_curves[].points[].value` | number or `null` | Pairs of the two labels at distances from `r_min_um` up to but excluding `r_max_um`. `null`: no cells that far apart. `0`: cells that far apart, none the requested pair. |
| `cross_interaction_curves[].p_global` | number or `null` | Extreme-rank-length global envelope test over the eligible bins |
| `neighborhood_territories[]` | section | DBSCAN clusters of abnormal cells: center, `radius_um`, `supporting_abnormal_cells`, `cluster_id` |
| `territory_profiles[]` | section | `cell_type_fractions` per territory; `below_registration_resolution` is true when the territory is smaller than the alignment error |

## Comparison (`PrePostResult`)

| Field | Type | Meaning |
| --- | --- | --- |
| `status_flags` | list | `PrePostNotAnatomicallyComparable` unless both results share `case_id` and `protein` and their timepoints are `pre` and `post`. The differences are then diagnostics only. |
| `declared_patient_id` | string, optional | Patient given with `--patient-id`; it replaces the `case_id` match |
| `delta_xi_um`, `delta_low_k_excess`, `delta_alpha`, `delta_anisotropy_index`, `delta_block_mean_variance_fraction`, `delta_territory_count` | section | Differences between the two results |
| `territory_summary` | section | Territory counts and differences in radius and supporting cells |
| `curve_comparisons[]` | list | `comparison_name`, `method`, `metric`, `availability`, `statistic`, `unavailable_reason`, `pooled_bin_p_value`, `margin`, `within_margin`, `interpretation` |
| `interpretation_text` | string | Summary sentence |

| `method` | Meaning |
| --- | --- |
| `pooled_bin_permutation` | `statistic` and `pooled_bin_p_value`. It shuffles summarized bin values, so it is not a per-cell permutation test. |
| `descriptive_margin` | `within_margin` is true when `max_abs_standardized_difference <= margin`. No p-value; not an equivalence test. `margin` and `within_margin` are `null` when no margin was set. |
| `unavailable` | The curve is absent from one result |

`availability` is `available` or `insufficient_data`. An unavailable comparison has
`statistic: null`. The two curves must share a distance axis: values are equal when
`|a-b| <= 1e-12 + 1e-12 * max(|a|, |b|)`, and a mismatch is `insufficient_data`.
