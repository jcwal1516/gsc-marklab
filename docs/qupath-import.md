# Measuring H&E nuclei from QuPath contours

`qupath_nuclei_slide`, in the Python client, imports a QuPath GeoJSON `FeatureCollection` of
classified nuclear annotations as a Marklab slide. Each polygon becomes one cell at its area
centroid, keeps its feature `id`, and takes its class from `properties.classification.name`.

```python
from upstream_formats import qupath_nuclei_slide

slide = qupath_nuclei_slide(
    "training_set_metastatic_roi_008_nuclei.geojson",
    slide_id="roi-008", patient_id="patient-1", group="group-a", coordinate_frame_id="roi-008-um",
    window=window,                      # GeoJSON Polygon or MultiPolygon in micrometres
    coordinate_scale_um=(0.23, 0.23),   # micrometres per source unit, X and Y
    classification_channel={
        "id": "nucleus_class", "label": "QuPath nucleus classification", "kind": "categorical",
        "levels": ["nuclei_apoptosis", "nuclei_lymphocyte", "nuclei_tumor"],
        "unit": "categorical", "measurement_status": "measured",
        "provenance": "PUMA v5 expert-corrected nuclear annotations"},
)
```

Each nucleus needs a class name and one closed, simple ring. Geometry needs the `upstream-formats`
extra (Shapely 2.1.2). Output arrays in `slide["observations"]` follow `slide["cell_ids"]`.

## Extracting nuclear measurements

Pass continuous channels with these IDs and units in `measurement_channels`. The stain channels
also need `he_rgb` (the RGB image in the polygons' pixel frame), `stain_vectors=(h, e)` and
`white_rgb`. A pixel belongs to a nucleus when its center is inside or on the contour.

| Observation ID | Unit | Measurement |
| --- | --- | --- |
| `nucleus_area_um2`, `nucleus_perimeter_um` | `um2`, `um` | Area and perimeter of the contour |
| `nucleus_circularity`, `nucleus_solidity` | `unitless` | 4π × area / perimeter² and area / convex hull area |
| `nucleus_shape_qxx`, `nucleus_shape_qxy` | `unitless` | `(Cxx − Cyy) / trace(C)` and `2 Cxy / trace(C)`, with C the covariance of position over the contour's area |
| `nucleus_neighbor_distance_um` | `um` | Distance to the nearest other centroid in the same window polygon (tissue fragment) |
| `nucleus_pixel_count` | `pixels` | Pixel centers inside or on the contour |
| `hematoxylin_mean_od`, `eosin_mean_od` | `OD` | Mean coefficients along the H and E stain vectors; negative values are kept |
| `hematoxylin_sd_od` | `OD` | Population standard deviation of the nuclear H signal |
| `hematoxylin_semivariance_x_od2`, `hematoxylin_semivariance_y_od2` | `OD2` | Half the mean squared H difference between adjacent pixel centers on each axis |
| `he_residual_rms_od` | `OD` | Root mean square optical density outside the H/E stain plane |

Optical density per RGB component is `log10((white + 1) / (intensity + 1))`, projected by least
squares onto the unit H and E vectors. The norm of `(qxx, qxy)` measures elongation, and the major
axis is at `atan2(qxy, qxx) / 2` modulo π in the image frame (y down). Pass that angle, weighted
by the norm, to [nematic orientation](nematic-orientation.md), or use the channels in a
[multiplex study](multiplex-study.md).

## Evidence

On one ROI of the CC0 [PUMA v5](https://doi.org/10.5281/zenodo.15050523) melanoma dataset
(168 nuclei, 0.23 µm/pixel), IDs and classes are exact and centroids are within 1e-9 µm of an
independent shoelace calculation. Area, nearest distance and mean stain coefficients agree with
independent calculations within 5.9 × 10⁻¹⁴ µm², 7.2 × 10⁻¹⁴ µm and 4.5 × 10⁻¹⁶ OD. Both
directories must be new and outside the checkout; `--reuse-source` reuses an earlier download.

```bash
VIRTUAL_ENV="$PWD/target/client-venv" \
  uv sync --project clients/python --locked --group test --extra upstream-formats --active
target/client-venv/bin/python examples/public-cohorts/validate_qupath_puma.py \
  ../marklab-data/puma-raw ../marklab-data/puma-validation
```

## Limits

- The evidence is one ROI and one stain calibration; calibrate stain vectors for your own slides.
- Only annotation polygons are read: no detections, holes, multipart nuclei or QuPath measurements.
- Cropped edges and missed nuclei inflate neighbor distances. A fragment with one nucleus has none.
- Nearly round nuclei have poorly resolved axes; set a minimum elongation before comparing groups.
