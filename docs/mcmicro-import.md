# MCMICRO quantification

```python
from upstream_formats import mcmicro_csv_slide

slide = mcmicro_csv_slide(
    "quantification/sample--unmicst_cell.csv",
    slide_id="sample",
    patient_id="patient-1",
    group="group-a",
    coordinate_frame_id="sample-local-um",
    window=window_in_local_micrometres,
    channels=channels,
    coordinate_scale_um=(x_um_per_pixel, y_um_per_pixel),
    channel_columns={"CD3": "CD3", "Ki67": "Antigen Ki67"},
)
```

One MCQuant CSV. Unique nonempty `CellID` mask labels become slide-qualified IDs.
`X_centroid,Y_centroid` = column,row in mask pixels. Use OME-XML
`PhysicalSizeX/Y` for local µm calibration. Older centroid names unsupported.
Continuous mean intensities only, excluding morphology (`Area`, `Eccentricity`).
Empty means missing, zero observed.

## Evidence

[nf-core/test-datasets](https://github.com/nf-core/test-datasets) `58806b1`, MIT.
[Validation](../examples/public-cohorts/validate_mcmicro.py) matched 1,621 tonsil
CyCIF IDs, areas and centroids exactly to the mask. Scaled coordinates and markers
matched an independent CSV read. Semi-synthetic component outputs, no documented
pipeline run or MCQuant version. Build script sets 0.65 µm/pixel in OME-XML.

```bash
target/spatial-reference-venv/bin/python -I examples/public-cohorts/validate_mcmicro.py \
  ../marklab-data/mcmicro-raw ../marklab-data/mcmicro-validation
```

Use the [reference environment](categorical-cooccurrence.md#evidence) and a new output directory.
