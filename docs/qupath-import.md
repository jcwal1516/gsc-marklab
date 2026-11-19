# Measuring H&E nuclei from QuPath contours

`qupath_nuclei_slide` imports one bounded QuPath GeoJSON `FeatureCollection` of
classified nuclear annotations into a Marklab slide. It preserves each GeoJSON
feature `id`, computes the nucleus point as the polygon's area centroid, and maps
`properties.classification.name` through a caller-declared categorical codebook.

```python
from upstream_formats import qupath_nuclei_slide

source = "training_set_metastatic_roi_008_nuclei.geojson"
slide_inputs = dict(
    slide_id="training_set_metastatic_roi_008",
    patient_id="caller-known-patient-id",
    group="caller-known-study-group",
    coordinate_frame_id="roi-008-local-um",
    window={
        "type": "MultiPolygon",
        "coordinates": [[[[0, 0], [235.52, 0], [235.52, 235.52],
                          [0, 235.52], [0, 0]]]],
    },
    coordinate_scale_um=(0.23, 0.23),
    classification_channel={
        "id": "nucleus_class",
        "label": "QuPath nucleus classification",
        "kind": "categorical",
        "levels": ["nuclei_apoptosis", "nuclei_lymphocyte", "nuclei_tumor"],
        "unit": "categorical",
        "measurement_status": "measured",
        "provenance": "PUMA v5 expert-corrected nuclear annotations",
    },
)
slide = qupath_nuclei_slide(source, **slide_inputs)
```

The caller must supply the patient, group, coordinate frame, physical observation
window, micrometres per source coordinate unit on each axis, and complete ordered
classification codebook. The importer does not infer patient identity or calibration
from filenames. The ROI name is not a patient identity. Source IDs become Marklab's
lossless slide-qualified cell IDs.

The importer accepts QuPath annotation objects with a class name and one closed,
simple exterior ring per nucleus. It rejects holes, multipart nuclei, detections,
upstream measurement fields, nonfinite coordinates and duplicate JSON fields.
It checks file size before JSON decoding and nucleus and vertex counts before
geometric processing. The `upstream-formats` optional dependency supplies Shapely 2.1.2.

## Extracting nuclear measurements

Pass the continuous channels you want in `measurement_channels`. Contours alone supply
shape and spacing. Stain measurements also require the matching brightfield RGB image
in the same pixel frame as the polygons. Cropping, mirroring or resampling one input
requires the same transform on the other. The calibration applies to each axis separately.

| Observation ID | Unit | Measurement |
| --- | --- | --- |
| `nucleus_area_um2`, `nucleus_perimeter_um` | `um2`, `um` | Area and perimeter of the physical contour |
| `nucleus_circularity`, `nucleus_solidity` | `unitless` | 4π × area / perimeter² and area / convex hull area |
| `nucleus_shape_qxx`, `nucleus_shape_qxy` | `unitless` | Axial elongation from the second moments of the filled contour |
| `nucleus_neighbor_distance_um` | `um` | Distance to the closest other nuclear centroid in the same tissue fragment |
| `nucleus_pixel_count` | `pixels` | Number of RGB pixel centers inside or on the contour |
| `hematoxylin_mean_od`, `eosin_mean_od` | `OD` | Mean signed coefficients along the declared H and E stain directions |
| `hematoxylin_sd_od` | `OD` | Population standard deviation of the nuclear H signal |
| `hematoxylin_semivariance_x_od2`, `hematoxylin_semivariance_y_od2` | `OD2` | Half the mean squared H difference between adjacent pixel centers along each image axis |
| `he_residual_rms_od` | `OD` | Root mean square optical density perpendicular to the H/E stain plane |

For example, this reads the matching PUMA TIFF with Pillow and measures H and E within
each traced nucleus. The white reference and stain vectors below reproduce the numerical
example. For a study, use a calibration appropriate to the slides and record it with the
scanner resolution and contour source.

```python
import numpy as np
from PIL import Image

with Image.open("training_set_metastatic_roi_008.tif") as image:
    if image.mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255):
        image = image.convert("RGB")
    if image.mode != "RGB":
        raise ValueError("Expected an opaque 8-bit RGB H&E image")
    rgb = np.asarray(image)

h = (0.650, 0.704, 0.286)
e = (0.072, 0.990, 0.105)
white = (255, 255, 255)
channels = [
    {"id": name, "label": label, "kind": "continuous", "unit": "OD",
     "measurement_status": "measured",
     "provenance": f"PUMA v5 ROI 008, 0.23 um/px, H={h}, E={e}, white={white}"}
    for name, label in [("hematoxylin_mean_od", "Mean nuclear hematoxylin OD"),
                        ("eosin_mean_od", "Mean nuclear eosin OD")]
]
slide = qupath_nuclei_slide(source, **slide_inputs, measurement_channels=channels,
                            he_rgb=rgb, stain_vectors=(h, e), white_rgb=white)
```

The arrays in `slide["observations"]` follow `slide["cell_ids"]` and
`slide["coordinates_um"]`. A multiplex study can use the same channel declarations
alongside `slide_inputs["classification_channel"]`. [Multiplex study recipes](multiplex-study.md)

**Stain and texture.** For each RGB component the optical density is
`log10((white + 1) / (intensity + 1))`. Least squares projects this vector onto
unit-length H and E directions. Negative coefficients are retained. Directions with
condition number above 1,000 are rejected. A large residual can flag pigment or
other color unexplained by the calibration. Stain density depends on preparation and
scanner response. For spatial texture, both pixel centers in a pair must fall inside
the nucleus. The X and Y lags are the corresponding micrometres per pixel. With zero
covered centers, the count is zero and stain measurements are missing. With no eligible
pair on one axis, that axis has a missing semivariance. The ROI and summed nuclear
bounding boxes each have a limit of 16,777,216 pixels, with 262,144 per box.
[QuPath stain separation](https://qupath.readthedocs.io/en/stable/docs/tutorials/separating_stains.html)

**Shape and alignment.** Let C be the covariance of position under uniform area within
the calibrated contour. The two components are `(Cxx − Cyy) / trace(C)` and
`2 Cxy / trace(C)`. Their norm measures elongation and goes to zero for a rotationally
symmetric nucleus. The major-axis direction is half their `atan2(qxy, qxx)`, modulo π,
in the image coordinate frame (y down). For an alignment analysis, supply that angle
and the norm as a weight to the nematic command, excluding zero-weight nuclei. Nearly
round nuclei have weakly resolved axes. Declare any minimum elongation before comparing
groups. [Nematic orientation](nematic-orientation.md)

**Nuclear spacing.** Each polygon in the observation window defines a tissue fragment.
Its holes are excluded when assigning centroids. Distances are Euclidean within each
fragment. Coincident annotations count as distinct nuclei at distance zero, and a
singleton fragment has a missing value. Centroids outside the window or on an ambiguous
shared boundary are rejected. The spacing calculation admits up to 4,096 fragments and
two million window vertices. These observed distances can be inflated by cropped edges
or missed nuclei. A mean over all available nuclei weights each contributing fragment
by its observed nucleus count. [Huang et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13388988/)

## Biological fixture validation

[`validate_qupath_puma.py`](../examples/public-cohorts/validate_qupath_puma.py)
uses one real biological ROI from the CC0 PUMA v5 dataset, “Melanoma Histopathology
Dataset with Tissue and Nuclei Annotations.” PUMA contains diagnostic melanoma
specimens with nuclei polygons adjusted in QuPath. The selected 1024 × 1024 ROI has
168 simple polygon annotations at the published 0.23 µm/pixel calibration: 141 tumor,
22 apoptosis, and 5 lymphocyte nuclei.

The validator downloads only the versioned 15,975,301-byte nuclei GeoJSON archive,
selects `training_set_metastatic_roi_008_nuclei.geojson`, and checks exact feature IDs
and classes. An independent signed-shoelace calculation checks every area centroid
within 1e-9 µm; it does not reuse Shapely or the adapter's centroid calculation.
The validator uses neutral format-validation patient/group values because the selected
ROI proves file interoperability rather than a patient-level scientific analysis.

The matching TIFF and contours were also checked at 0.23 µm/pixel with the
calibration above. Independent pixel-center tests counted the same 51,206 nuclear
pixel observations. The maximum absolute error across the 168 nuclei was
5.9 × 10⁻¹⁴ µm² for area, 7.2 × 10⁻¹⁴ µm for nearest distance and 4.5 × 10⁻¹⁶ OD
for either mean stain coefficient. Integrating the two shape components by
quadrature on triangulated polygons agreed within 7.4 × 10⁻¹⁵. Both downstream
commands ran on those measurements. The H/E vector semivariogram counted all
14,028 unordered pairs, and the elongation-weighted global nematic order was
0.176506. These checks cover one melanoma ROI and one calibration.

Install the declared optional geometry dependency into the existing client environment:

```bash
VIRTUAL_ENV="$PWD/target/client-venv" \
  uv sync --project clients/python --locked --group test --extra upstream-formats --active
```

Run a new bounded download and validation outside the checkout:

```bash
target/client-venv/bin/python examples/public-cohorts/validate_qupath_puma.py \
  /absolute/new/path/puma-raw \
  /absolute/new/path/puma-validation
```

Reuse an already preserved archive without modifying it:

```bash
target/client-venv/bin/python examples/public-cohorts/validate_qupath_puma.py \
  /absolute/existing/path/puma-raw \
  /absolute/new/path/puma-validation-reuse \
  --reuse-source
```

Primary source: [PUMA v5 Zenodo record](https://zenodo.org/records/15050523), DOI
[`10.5281/zenodo.15050523`](https://doi.org/10.5281/zenodo.15050523). The record
declares CC0-1.0 and identifies the nuclei archive used here. QuPath documents
GeoJSON object export in its [annotation measurement and export
guide](https://qupath.readthedocs.io/en/stable/docs/advanced/exporting_annotations.html).
