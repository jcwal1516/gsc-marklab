# Pathology architecture

```sh
marklab pathology architecture \
  --recipe examples/pathology-architecture/recipe.json --out out/architecture
```

## Recipe

[V1 schema](../src/pathology_architecture/input.rs) · [Synthetic example](../examples/pathology-architecture/recipe.json). Reject unknown fields.
Supply upstream segmentations and provenance, ≤16 ordered architecture classes,
one µm frame per slide (`slide_id`, `patient_id`, `coordinate_frame_id`).
In Python, `upstream_formats.qupath_architecture_slide` maps QuPath classes to layers,
`marklab_client.run_pathology_architecture` executes.

- `window` = artifact-free MultiPolygon containing all layers. Each disjoint,
  non-touching `epithelium` piece is one component. Nonoverlapping `architecture_regions`
  (`id`, `class`, `geometry`) classify by interior point, default `unclassified`.
- Optional MultiPolygons `lumens`, `mucin`, `front_exclusions`.
  `declared_front` MultiLineString serves only for validation.
- Optional cells/spots need `id`, `x_um`, `y_um`. Spots add `diameter_um`.
  Cells add `epithelial` and nucleus area, perimeter, convex area, major/minor axes
  and `major_axis_angle_rad` from +x toward +y.
- `limits` caps geometry, cells, spots and memory. Budget ceiling 75% RAM,
  minimum/fallback 8 GiB. Recipe ≤ceiling/16.

## Method

1. Close epithelium ∪ lumens ∪ mucin by `closing_radius_um`. Fill holes, clip to
   tissue and discard pieces below `minimum_bulk_area_um2`.
2. Front = bulk boundary outside exclusions and beyond `tissue_edge_tolerance_um`.
   Compare declared front in both directions (mean, p95, maximum distance).
3. Signed front distance is negative inside bulk. Use 2–33 increasing `band_edges_um`, left-closed, final upper
   edge included. Width ≥2×`boundary_uncertainty_um`.

## Outputs

Write `result.json` and matching CSVs to a new or empty directory.

- `components.csv` reports area, perimeter, holes, enclosed lumens, `4πA/P²`, distance,
  band and absolute turning/smoothed length (`contour_sample_spacing_um`,
  `curvature_smoothing_um`). Optional Zhang–Suen `branching` gives skeleton length,
  branch-point and end-point counts at `pixel_size_um`, and per mm² in `bands.csv`. To remove corner spurs set
  `minimum_branch_length_um` near epithelial width.
- `cells.csv` reports containing class, own distance/band, circularity `4πA/P²`,
  solidity A/convex area, aspect ratio and `cos(2Δθ)` to nearest front
  (+1 parallel, −1 perpendicular).
- `bands.csv` reports tissue, epithelial and per-class band areas. `spots.csv` reports spot center distance/band, disk fractions in tissue,
  bulk and each class. `slide-NNN-architecture.geojson` maps bulk, front and component points.

Optional `budding` requires 1–`maximum_cells` epithelial cells per component (ITBCC 4),
beyond `mucin_exclusion_um`. Maximize count over front-centered circles of
`hotspot_area_mm2`. Scale to 0.785 mm² without edge correction.
Grade the unrounded rate as Bd1 below 5, Bd2 from 5 to <10, Bd3 from 10.

## Evidence

Exact synthetic areas, distances, turning, skeletons and hotspots only. No public cohort
or pathologist comparison. Without review or cytokeratin confirmation, fragments,
tangential glands or classification errors can mimic buds. Polygonal offsets/disks
use 0.05-radian steps. Check `maximum_buffer_chord_error_um`.
