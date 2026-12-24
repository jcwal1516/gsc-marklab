# Pathology maps

```sh
marklab pathology maps --recipe examples/pathology-maps/recipe.json --out out/pathology-maps
```

[Schema](../src/pathology_maps/input.rs) · Rust `marklab::pathology::analyze_pathology_maps`. [Strict v1 example](../examples/pathology-maps/recipe.json).
Use actual tissue outlines, not sampled patch unions. Supply ordered phenotypes,
numeric/binary marker and provenance. `measurement_status` accepts `measured`,
`imported_prediction`, `morphology_prediction` or `derived_summary`.
Use null for missing markers and probabilities summing to one per cell.

## Method

- Signed annotation bands (negative inside) report cell count, mean observed marker,
  summed type probabilities and densities/mm². Validate `boundary_uncertainty_um`
  against width without propagation.
- ≤16 radii. Report neighbor count, mean probabilities and `exp(−Σp ln p)`.
  Dominant type requires share ≥`dominance_threshold` (>0.5), `minimum_neighbors`
  and complete window support. Labels describe composition, not learned niches.
- Local Moran `I_i=z_i mean(z_neighbors)` uses population variance. Shuffle within
  `stratum` including the focal cell, unlike conditional GeoDa/PySAL. Adjust by
  maximum absolute statistic over cells, then multiply by slide count.
  Labels include `high_high_hotspot`, `low_low_coldspot`, `high_low_outlier`, `low_high_outlier`.
  Correct separately for more markers or radii. No patient inference.

## Outputs

New/empty directory. `result.json`, `report.md` and per slide a local-Moran SVG,
one neighborhood SVG/radius and `slide-NNN-maps.geojson` in µm.

## Evidence

Hand calculations and small exact permutation sets only.
