# Categorical co-occurrence

`marklab numerics categorical-co-occurrence` measures, at each radius, whether cells of one
class have more or fewer neighbors of another class than the classes' shares of all neighbor
pairs would give. It is the statistic of Squidpy `gr.co_occurrence`, at the Experimental tier
for the observed score ([tiers](capabilities.md)).

```bash
marklab numerics categorical-co-occurrence --input request.json --out result.json
```

For radius `r`, let `N[s,t,r]` be the number of directed pairs of distinct cells, from class
`s` to class `t`, at distance at most `r`. Let `D[s,r]` and `D[t,r]` be the classes' edge
incidences and `T[r]` the total number of directed pairs.

```text
score = N[s,t,r] * T[r] / (D[s,r] * D[t,r])
```

One means the target's share of the source's neighbors equals its share of all pair
endpoints. Above one is enrichment, below one is depletion.

## Request and result

The request is strict JSON with format `marklab.categorical_cooccurrence`, version `1`.

| Field | Meaning |
| --- | --- |
| `coordinate_frame_id`, `coordinate_unit` | Frame name; the unit must be `micrometer` |
| `window` | GeoJSON `MultiPolygon` that contains every cell |
| `channel` | `id`, `label`, `kind`, `unit`, `measurement_status`, `provenance` and the ordered `classes` |
| `cells` | `id`, `x_um`, `y_um`, `class_id` |
| `radii_um` | Increasing positive radii |
| `limits` | `maximum_input_bytes`, `maximum_points`, `maximum_classes`, `maximum_radii`, `maximum_output_matrix_bytes`, `maximum_directed_pair_visits`, `maximum_retained_bytes` |

The result (`marklab.categorical_cooccurrence_result`, version `1`) has one matrix per radius.
Each entry gives an ordered class pair's `directed_pair_count`, `source_edge_incidence`,
`target_edge_incidence`, and a `score` with status `available`, or `null` with status
`unavailable_zero_edge_incidence`.

## Evidence

On 1,107 cells and 19 classes of Schürch CODEX ROI `reg001_A`, at 10, 25, 50 and 100 µm,
Marklab equals an independent integer-count formula exactly (tolerance `1e-12`) and Squidpy
1.8.3 matches the same formula within 3.56e-15.

```bash
target/spatial-reference-venv/bin/python \
  examples/public-cohorts/validate_squidpy_cooccurrence.py \
  ../schurch-source ../cooccurrence-validation
```

The environment needs Squidpy 1.8.3; [`schurch.py`](../examples/public-cohorts/schurch.py)
downloads the source. Both directories must be outside the checkout.

## Limits

- The score is descriptive. It has no null distribution and no test.
- It is normalized by edge incidence, not by global class prevalence, and it is not a
  pair-correlation or cross-G function.
