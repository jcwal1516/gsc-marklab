# Multiplex studies

`marklab study` takes a multiplex panel, with several markers measured on every cell across many
slides and patients, and tests whether each marker's spatial autocorrelation differs between two
patient groups. Every patient counts once. It runs entirely in Rust.

```sh
marklab study describe
marklab study run \
  --recipe examples/multiplex-study/recipe.json \
  --project out/multiplex-project \
  --out out/multiplex-report
```

- `study describe` prints the supported inputs, design and limits as JSON.
- `--out` must be new or empty. It receives `result.json`, `report.md` and `manifest.json`.
- `--project` stores finished work, so an interrupted run resumes and unchanged slides are
  reused. `--through-slides N` stops after N slides without writing a report. A different
  marklab build recomputes every slide.

## Recipe

JSON, version 1 or 2; unknown fields are errors. The example recipe is a synthetic template.

| Field | Contents |
| --- | --- |
| `format`, `version`, `study_id` | `marklab.multiplex_study_recipe`, 1 or 2, your study name |
| `channels` | the markers: `id`, `label`, `kind` (`continuous`, `binary` with unit `unitless`, or `categorical` with unit `categorical` and its `levels`), `unit`, `measurement_status`, `provenance` |
| `design` | `selected_channels`, `radius_um`, `weight_policy` (`binary_symmetric`, `binary_symmetric_including_isolates` or `row_standardized`), `group_a`, `group_b`, `permutations`, `seed`, `alpha` |
| `slides` | `slide_id`, `patient_id`, `group`, `coordinate_frame_id`, `window` (MultiPolygon), `cell_ids` (unique across the study), `coordinates_um`, and `observations` for every channel |
| `limits` | optional caps on cells, edges, work and memory |

`null` means not measured and is never treated as zero. Categorical channels are carried in the
data but not tested.

### File-backed slides (version 2)

A version 2 slide can name a cell table (CSV or Parquet, with the
[`analyze` columns](../README.md#quick-start) plus `cell_id`) and a GeoJSON mask instead of
carrying its cells inline:

```json
{"slide_id": "S1", "patient_id": "P1", "group": "reference", "coordinate_frame_id": "S1-um",
 "cells": {"path": "s1.csv", "mask": "s1.geojson",
           "columns": {"CD3": "local_dab_od", "positive": "mark",
                       "compartment": "histologic_compartment"}}}
```

- `columns` maps every channel to a table column of its kind. Binary: `mark`. Continuous:
  `mark_probability`, `tumor_probability`, `nucleus_area_um2`, `local_dab_od`,
  `local_hematoxylin_od`. Categorical: `histologic_compartment`, `slide_region`, `block_id`,
  `stain_batch`.
- The mask is the slide's window. Rows are kept exactly as `analyze` keeps them.
- Paths resolve relative to the recipe file. The library's `execute_multiplex_study_file` does
  the same; `analyze_multiplex_study` and `execute_multiplex_study` need absolute paths.
- Cell IDs become `"{length}:{slide_id}:{cell_id}"`, where length is the slide ID's byte count.

## Method

For each selected channel on each slide, Moran's I and Geary's C use the radius graph of the
cells that have a value for that channel. A patient's value is the mean of their slides. The two
groups are compared by shuffling whole patients, with a single-step Max-T correction across
the selected channels.

The strict `binary_symmetric` and `row_standardized` policies make a slide unavailable when an
observed cell has no neighbors. `binary_symmetric_including_isolates` keeps those cells with
zero weight ([weight conventions](public-api.md#spatial-autocorrelation-weights)). If a slide
needed for a marker is unavailable, that marker's patient test does not run; nothing is dropped.

## Python client

`clients/python/marklab_client.py` calls `marklab` and needs only the standard library.
`cell_table_slide` builds a slide from rows such as `csv.DictReader`, `anndata_slide` from an
in-memory AnnData object (tested with 0.12.4), and `run_study` runs a recipe dict.

## Evidence

On the [Schürch CODEX cohort](validation-schurch.md) (35 patients, 70 images), Moran/Geary
values agree with independent SciPy-based calculations within 2.5e-15 and the patient Max-T
p-values within Monte Carlo error. The workflow is Experimental with
`binary_symmetric_including_isolates` weights and Research with the other policies
([capabilities](capabilities.md#command-maturity)).

## Limits

- Not calibrated across tissue shapes or validated at whole-slide scale. A study holds 200,000
  cells by default and at most 2 million, with at most 100 million edge evaluations.
- Missing values change the graph, and so change what is measured.
- Markers measured on the same cells are not independent samples.
- No covariates, ROI weighting, spatial permutation nulls or custom graphs.
