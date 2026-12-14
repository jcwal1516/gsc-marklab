# Steinbock object-table import

`steinbock_csv_slide`, in the Python client, imports one image's pair of Steinbock object CSV
files as a Marklab slide: the mean-intensity table from `intensities/` and the matching table
from `regionprops/`. The two are joined on `Object`; a missing, extra or duplicated object is an
error.

```python
from upstream_formats import steinbock_csv_slide

slide = steinbock_csv_slide(
    "steinbock/intensities/roi-1.csv",
    "steinbock/regionprops/roi-1.csv",
    slide_id="roi-1",
    patient_id="patient-1",
    group="group-a",
    coordinate_frame_id="roi-1-local-um",
    window=window_in_local_micrometres,
    channels=channels,
    coordinate_scale_um=(x_um_per_pixel, y_um_per_pixel),
    channel_columns={"CD3": "CD3", "CD8": "CD8a"},
)
```

| Input | Meaning |
|---|---|
| `Object` | Cell identity, kept inside Marklab's slide-qualified cell ID |
| `centroid-1`, `centroid-0` | X (column) and Y (row) in pixels, in scikit-image order |
| `channel_columns` | Marklab channel ID to intensity column; continuous channels only |
| `coordinate_scale_um` | Micrometres per pixel on X and Y. For IMC, `images.csv` may give `acquisition_width_um / width_px` and `acquisition_height_um / height_px`. |
| `window` | Observation window in the same micrometre frame |

An empty marker field is a missing value; a zero is an observed zero.

## Evidence

[`validate_steinbock.py`](../examples/public-cohorts/validate_steinbock.py) reads one eight-object
ROI of the [BodenmillerGroup TestData v1.0.7](https://github.com/BodenmillerGroup/TestData/releases/tag/v1.0.7)
IMC mock dataset (CC BY 4.0). IDs, coordinates and marker values equal an independent reading of
the files exactly, through both `steinbock_csv_slide` and an H5AD read by `anndata_slide`
(AnnData 0.12.4).

```bash
target/client-venv/bin/python examples/public-cohorts/validate_steinbock.py \
  ../marklab-data/steinbock-raw ../marklab-data/steinbock-validation
```

Both directories must be new and outside the checkout; `--reuse-source` reuses an earlier download.

## Limits

- The evidence is mock data from real Steinbock output, not a biological cohort.
- One ROI per call. Masks, neighbor graphs, multi-image indices, FCS files and phenotype labels
  are not imported, and morphology columns cannot be channels.
- The tables carry no physical calibration, so the scales are yours to supply and check.
