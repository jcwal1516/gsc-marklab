# Pathology architecture

`marklab pathology architecture` measures tumor epithelium from polygons you supply. It derives
the invasive front, then reports architecture, fragmentation, tumor budding and nuclear shape by
distance band from that front, and places cells and spatial-transcriptomic spots in those bands.
It does not segment or classify; draw or predict the regions upstream.

```sh
marklab pathology architecture \
  --recipe examples/pathology-architecture/recipe.json --out out/architecture
```

The output directory must be new or empty. The example is synthetic.

## Recipe

Version 1 JSON; unknown fields are errors. Coordinates are micrometers, one frame per slide.

| Field | Contents |
| --- | --- |
| `architecture` | `classes` in order (up to 16), how they were assigned and the source |
| `epithelium`, `declared_front`, `cells`, `spots` | how each layer was produced and its source |
| `design` | `closing_radius_um`, `minimum_bulk_area_um2`, `tissue_edge_tolerance_um`, `band_edges_um` (2 to 33 increasing signed distances), `contour_sample_spacing_um`, `curvature_smoothing_um` |
| `design.budding` | optional, needs cells: `maximum_cells` per bud (ITBCC uses 4), `hotspot_area_mm2` (ITBCC uses 0.785), `mucin_exclusion_um` |
| `design.branching` | optional: `pixel_size_um`, `minimum_branch_length_um` |
| `limits` | optional caps on geometry, cells, spots and memory |

Each slide has `slide_id`, `patient_id`, `coordinate_frame_id` and:

| Field | Contents |
| --- | --- |
| `window` | tissue outline (MultiPolygon), artifacts removed; every other layer lies inside it |
| `epithelium` | MultiPolygon; each piece is one component, and pieces must not touch |
| `architecture_regions` | `id`, `class`, `geometry`; no overlaps; a component takes the class of the region holding its interior point, otherwise `unclassified` |
| `boundary_uncertainty_um` | bands narrower than twice this are rejected |
| `lumens`, `mucin`, `front_exclusions` | optional MultiPolygons |
| `declared_front` | optional hand-drawn MultiLineString, used only to check the derived front |
| `cells` | optional: `id`, `x_um`, `y_um`, `epithelial`, and `nucleus` (`area_um2`, `perimeter_um`, `convex_area_um2`, `major_axis_um`, `minor_axis_um`, `major_axis_angle_rad` counterclockwise from +x) |
| `spots` | optional: `id`, `x_um`, `y_um`, `diameter_um` |

In the Python client, `upstream_formats.qupath_architecture_slide` converts a QuPath annotation
export into a slide by mapping each QuPath class to a layer, and
`marklab_client.run_pathology_architecture` runs the command.

## Method

- **Tumor bulk.** The union of epithelium, lumens and mucin, closed by `closing_radius_um`, with
  holes filled, clipped to the window. Pieces under `minimum_bulk_area_um2` are dropped.
- **Front.** The bulk boundary farther than `tissue_edge_tolerance_um` from the tissue edge and
  outside `front_exclusions`. With a `declared_front`, the result reports the mean,
  95th-percentile and maximum distance between the two fronts in each direction.
- **Bands.** Signed distance to the front, negative inside the bulk. A band includes its lower
  edge and excludes its upper edge, except the last. Each band reports tissue area, epithelial
  area and the epithelial area of each class.
- **Components.** Area, perimeter, holes, enclosed lumens, isoperimetric quotient
  `4*pi*area/perimeter^2`, front distance and band. Mean absolute curvature is the summed
  turning angle of the smoothed contour over its length. With `branching`, a Zhang-Suen skeleton
  gives branch points and skeleton length per mm² of component area.
- **Cells and nuclei.** A cell takes the class of the component containing it and its own front
  distance and band. Nuclei report circularity `4*pi*area/perimeter^2`, solidity
  `area/convex_area`, aspect ratio and front alignment
  `cos(2*(nucleus angle - nearest front segment angle))`: +1 parallel, -1 perpendicular.
- **Spots.** Front distance and band of the center, and the fraction of the disk inside
  tissue, inside the bulk and covered by each class.
- **Budding.** A bud is an epithelial component with 1 to `maximum_cells` epithelial cells, not
  in or within `mucin_exclusion_um` of mucin. The hotspot is the circular field of
  `hotspot_area_mm2`, centered on the front, that holds the most buds. Its count is scaled to
  0.785 mm² and graded Bd1 (0 to 4), Bd2 (5 to 9) or Bd3 (10 or more).

## Outputs

`result.json` holds everything. `components.csv`, `bands.csv`, `cells.csv` and `spots.csv` hold
the same rows as tables. `slide-NNN-architecture.geojson` holds the bulk, front and component
points in the slide's micrometer frame.

## Evidence

Research tier ([capabilities](capabilities.md#command-maturity)). Areas, distances, turning
angles, skeleton counts and hotspot counts match exact answers on synthetic shapes. There is no
public real-data demonstration and no comparison with a pathologist-drawn front.

## Limits

- Results describe the polygons you supplied. Without cytokeratin confirmation or pathologist
  review, a "bud" can be a tangentially cut gland, a fragment or a misclassified cell.
- The hotspot count is not rescaled for the part of the field outside tissue.
- Offsets and disks are polygons with a 0.05-radian step; `maximum_buffer_chord_error_um`
  reports the largest resulting error.
- Skeleton spurs grow into convex corners. Set `minimum_branch_length_um` near the typical
  epithelial width.
