# Pathology maps

`marklab pathology maps` produces three maps per slide: how a marker and cell density change
with distance from an annotated structure, what mix of cell types surrounds each cell, and
where one marker has local hotspots and outliers. It works from cell measurements and
annotations you supply and does not segment tissue.

```sh
marklab pathology maps --recipe examples/pathology-maps/recipe.json --out out/pathology-maps
```

The output directory must be new or empty. Rust: `marklab::pathology::analyze_pathology_maps`.

## Recipe

Version 1 JSON; unknown fields are errors. Start from the synthetic example.

| Field | Contents |
| --- | --- |
| `marker` | one numeric or yes/no measurement: `name`, `unit`, `provenance` and `measurement_status` (`measured`, `imported_prediction`, `morphology_prediction` or `derived_summary`) |
| `phenotypes` | cell-type `names` in order, with status and provenance |
| `design` | `profile_edges_um`, `neighborhood_radii_um` (up to 16), `minimum_neighbors`, `dominance_threshold` (above 0.5), `local_radius_um`, `permutations`, `seed`, `alpha` |
| `slides` | `slide_id`, `patient_id`, `coordinate_frame_id`, `window` (MultiPolygon), `annotations`, `cells` |
| annotation | `id`, `geometry` (MultiPolygon), `provenance`, `boundary_uncertainty_um` |
| cell | `id`, `x_um`, `y_um`, `marker` (`null` if missing), `phenotype_probabilities` (one per type, summing to 1), `stratum` (the group within which marker values are shuffled) |

## Method

- **Distance profiles.** Distance to an annotation is negative inside it and positive outside.
  Each band reports cell counts, the mean observed marker, the expected count of each cell type
  (the sum of its probabilities) and densities per mm².
- **Neighborhoods.** For each radius, every cell gets its neighbor count, the mean probability
  of each cell type and the effective diversity `exp(-sum(p*ln(p)))`. It is labeled with a
  dominant type when that type's share reaches `dominance_threshold`, it has
  `minimum_neighbors` and the full circle lies inside the window.
- **Hotspots.** Local Moran's I, `I_i = z_i * mean(z_neighbors)`, with `z` standardized by the
  population variance. The null shuffles every marker value within its stratum. P-values are
  adjusted across cells with the maximum absolute statistic, then multiplied by the number of
  slides. Significant cells are labeled `high_high_hotspot`, `low_low_coldspot`,
  `high_low_outlier` or `low_high_outlier`.

## Outputs

Per slide: `result.json`, `report.md`, a local-Moran SVG, one neighborhood SVG per radius and
`slide-NNN-maps.geojson`, in the micrometer frame you supplied.

## Evidence

Research tier ([capabilities](capabilities.md#command-maturity)). Results match hand-computed
answers and exact enumeration of small permutation sets. No public real-data demonstration.

## Limits

- Hotspots are statements about one slide, not about patients. The correction covers one
  marker at one radius; correct for further markers or radii yourself.
- The null shuffles the tested cell's value too, unlike the conditional permutation in GeoDa
  and PySAL, and uses the population variance. Match both before comparing values.
- Distance profiles need the real tissue outline as the window, not a union of sampled patches.
- Annotation boundary uncertainty is checked against band width but not propagated.
- Neighborhood labels describe the composition you supplied. They are not learned niches.
