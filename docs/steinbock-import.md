# Steinbock object tables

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

One ROI. Require one-to-one `Object` join, retained in slide-qualified IDs.
scikit-image `centroid-1` is X, `centroid-0` Y. Supply local µm window and scales.
Check `images.csv` acquisition width/height in µm divided by corresponding pixel count.
Continuous intensities only. Empty means missing, zero observed.
No morphology channels, masks, graphs, multi-image indices, FCS or phenotype import.

## Evidence

[Eight-object IMC mock](https://github.com/BodenmillerGroup/TestData/releases/tag/v1.0.7)
(CC BY 4.0). [Independent read](../examples/public-cohorts/validate_steinbock.py)
matched IDs, coordinates and markers exactly through CSV and `anndata_slide`
(H5AD, AnnData 0.12.4). No biological validation.

```bash
target/client-venv/bin/python examples/public-cohorts/validate_steinbock.py \
  ../marklab-data/steinbock-raw ../marklab-data/steinbock-validation
```

[Client environment](qupath-import.md#evidence). Use new external directories or `--reuse-source`.
