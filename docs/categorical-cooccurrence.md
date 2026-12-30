# Categorical co-occurrence

```bash
marklab numerics categorical-co-occurrence --input request.json --out result.json
```

For directed distinct-cell pairs within r (inclusive), N[s,t,r] counts class s→t,
T[r] all pairs and D each class’s edge incidence.

```text
score = N[s,t,r] * T[r] / (D[s,r] * D[t,r])
```

One denotes equal target shares among source neighbors and all endpoints.
Above/below one indicates enrichment/depletion. No null test. This differs from
prevalence normalization, pair correlation and cross-G.

## Request and result

[Strict schema](../src/categorical_cooccurrence.rs) `marklab.categorical_cooccurrence` v1.

- `coordinate_frame_id`, `coordinate_unit=micrometer`, containing MultiPolygon `window`.
- `channel` with id, label, kind, unit, measurement status, provenance and ordered classes.
- `cells` with `id,x_um,y_um,class_id`. Positive increasing `radii_um`.
- Set every `RequestLimits` ceiling.

`marklab.categorical_cooccurrence_result` v1 gives one matrix per radius with
`directed_pair_count`, source/target edge incidence and `score`.
Zero incidence gives null (`unavailable_zero_edge_incidence`), otherwise `available`.

## Evidence

Schürch `reg001_A`, 1,107 cells, 19 classes, 10/25/50/100 µm.
Exact integer oracle match (limit 1e-12), Squidpy 1.8.3 `gr.co_occurrence` within 3.56e-15.
[Download](../examples/public-cohorts/schurch.py) and write results outside checkout.

```bash
uv venv --python 3.12 target/spatial-reference-venv
uv pip install --python target/spatial-reference-venv/bin/python \
  squidpy==1.8.3 scikit-gstat==1.0.23 tifffile
target/spatial-reference-venv/bin/python \
  examples/public-cohorts/validate_squidpy_cooccurrence.py \
  ../schurch-source ../cooccurrence-validation
```
