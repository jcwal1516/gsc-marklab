# MCMICRO quantification import

`mcmicro_csv_slide`, in the Python client, imports one MCMICRO single-cell quantification table,
the per-sample CSV that MCQuant writes under `quantification/`, as a Marklab slide.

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

| Input | Meaning |
|---|---|
| `CellID` | Segmentation-mask label, kept inside Marklab's slide-qualified cell ID |
| `X_centroid`, `Y_centroid` | Column and row in mask pixels |
| `channel_columns` | Marklab channel ID to mean-intensity column; continuous channels only |
| `coordinate_scale_um` | Micrometres per pixel on X and Y, from the mask's or image's OME-XML `PhysicalSizeX` and `PhysicalSizeY` |
| `window` | Observation window in the same micrometre frame |

A missing, empty or duplicated `CellID` is an error. An empty marker field is a missing value; a
zero is an observed zero.

## Evidence

[`validate_mcmicro.py`](../examples/public-cohorts/validate_mcmicro.py) reads the tonsil CyCIF test
output of [nf-core/test-datasets](https://github.com/nf-core/test-datasets) at commit `58806b1`
(MIT license, 1,621 cells). The table's cell IDs, areas and centroids match its segmentation mask
exactly, the mask's OME-XML gives 0.65 µm per pixel, and the adapter returns the IDs, scaled
centroids and marker values of an independent reading of the CSV.

```bash
target/spatial-reference-venv/bin/python -I examples/public-cohorts/validate_mcmicro.py \
  ../marklab-data/mcmicro-raw ../marklab-data/mcmicro-validation
```

The output directory must be new.

## Limits

- The files come from MCMICRO's component tools, not one documented pipeline run, and the MCQuant
  version is not recorded.
- The 0.65 µm pixel size is written by the test-data build script, not read from instrument files.
- The tile is a semi-synthetic test layout, not a cohort.
- The morphology columns (`Area`, `Eccentricity` and the rest) cannot be channels, and older
  tables with other centroid column names are not read.
