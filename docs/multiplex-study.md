# Multiplex studies

```sh
marklab study describe
marklab study run \
  --recipe examples/multiplex-study/recipe.json \
  --project out/multiplex-project \
  --out out/multiplex-report
```

`describe` prints inputs, design and limits. `--project` resumes and reuses unchanged
slides until the build changes. `--through-slides N` checkpoints after N slides
without publishing. New/empty `--out` receives `result.json`, `report.md` and `manifest.json`.

## Recipe

[Strict JSON example](../examples/multiplex-study/recipe.json).
`marklab.multiplex_study_recipe` v1/v2. Declare study, channels, design, slides and optional
limits. Use continuous, binary (`unitless`) or categorical (`categorical`, ordered levels)
channels with provenance and measurement status. Categorical data are retained but
untested. Null denotes missing, distinct from zero. Inline slides require globally
unique cell IDs, MultiPolygon window, coordinates and aligned observations.
Defaults are 100,000 cells per slide, 200,000 per study and 50 million edge evaluations.
Maxima are 1 million, 2 million and 100 million.

### File-backed slides (version 2)

Replace inline data with CSV/Parquet ([analyze columns](../README.md#use-your-own-data)
plus `cell_id`) and GeoJSON window. Same retention as `analyze`.

```json
{"slide_id": "S1", "patient_id": "P1", "group": "reference", "coordinate_frame_id": "S1-um",
 "cells": {"path": "s1.csv", "mask": "s1.geojson",
           "columns": {"CD3": "local_dab_od", "positive": "mark",
                       "compartment": "histologic_compartment"}}}
```

Map every channel. Binary uses `mark`. Continuous accepts `mark_probability`,
`tumor_probability`, `nucleus_area_um2`, `local_dab_od` or `local_hematoxylin_od`.
Categorical accepts `histologic_compartment`, `slide_region`, `block_id` or `stain_batch`.
IDs become `"{slide_id byte length}:{slide_id}:{cell_id}"`.
CLI and `execute_multiplex_study_file` resolve recipe-relative paths.
`analyze_multiplex_study` and `execute_multiplex_study` need absolute paths.

## Method

For each selected marker build a radius graph on observed cells. Missingness changes
that graph. `binary_symmetric` and `row_standardized` reject isolates.
`binary_symmetric_including_isolates` keeps them with zero weight.
Average slide Moran I and Geary C equally per patient. One slide with an unavailable
selected marker blocks patient inference for every marker. Shuffle patients for
single-step Max-T across markers.

## Python client

Use the [standard library client](../clients/python/marklab_client.py) with
`cell_table_slide` for rows such as `csv.DictReader`, `anndata_slide` for in-memory
AnnData 0.12.4, `run_study` for recipe dicts.

## Evidence

The Experimental evidence covers [Schürch two-group Max-T](validation-schurch.md#agreement-with-scipy)
with `binary_symmetric_including_isolates`. Other weights can also return `experimental`. No shape calibration or whole-slide
validation. Markers on shared cells are dependent.
No covariates, ROI weights, spatial permutation nulls or custom graphs.
