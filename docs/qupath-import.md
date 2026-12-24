# QuPath nuclei

Requires `upstream-formats` (Shapely 2.1.2). Each GeoJSON FeatureCollection annotation
needs one closed simple polygon, `id` and `properties.classification.name`.
Position = area centroid. No detections, holes, multipart nuclei or exported measurements.
Observations follow `cell_ids`.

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

## Extracting nuclear measurements

Pass continuous `measurement_channels`. For stain channels provide aligned `he_rgb`,
`stain_vectors=(h,e)` and `white_rgb`. Include pixels centered inside or on contours.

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

Project channel `log10((white+1)/(intensity+1))` onto unit H/E vectors by least squares.
Elongation = norm(qxx,qxy), axis = atan2(qxy,qxx)/2 modulo π (image y down).
Weight [nematic orientation](nematic-orientation.md) by elongation. Exclude near-round
nuclei with unresolved axes. Cropping and missed cells inflate distances.
Singleton fragments have no neighbor. [Multiplex inputs](multiplex-study.md).

## Evidence

[CC0 PUMA v5](https://doi.org/10.5281/zenodo.15050523), one melanoma ROI, 168 nuclei,
0.23 µm/pixel. Exact IDs/classes. Shoelace centroid error ≤2.85e-14 µm
(limit 1e-9), area ≤5.9e-14 µm², distance ≤7.2e-14 µm and mean stain ≤4.5e-16 OD.
Recalibrate stains per pipeline. Use new external directories or `--reuse-source` to reuse a download.

```bash
VIRTUAL_ENV="$PWD/target/client-venv" \
  uv sync --project clients/python --locked --group test --extra upstream-formats --active
target/client-venv/bin/python examples/public-cohorts/validate_qupath_puma.py \
  ../marklab-data/puma-raw ../marklab-data/puma-validation
```
