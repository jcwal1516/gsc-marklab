# Group centrality

```bash
marklab graph group-centrality --input request.json --out result.json
```

`nodes` carry `id`, `coordinates_um=[x,y]` and `group_id`. Join cells ≤`radius_um`
apart without direction or weights. Require ≥2 groups and one edge.
Set all [GraphGroupCentralitySpec limits](../crates/marklab-graph/src/group_centrality.rs).

`marklab.graph_group_centrality` v1 reports graph counts and descriptive
[Squidpy](https://squidpy.readthedocs.io/en/stable/api/squidpy.gr.centrality_scores.html)/NetworkX
scores per group S. Let n count outside nodes.

- `degree_centrality` = distinct outside neighbors / n.
- `closeness_centrality` = n / sum of shortest distances from S to reachable outsiders.
  Unreachable nodes only increase n, so scores may exceed 1.
- `average_clustering` averages local coefficients within S (degree ≤1 gives zero).

## Evidence

[Schürch reg001_A](categorical-cooccurrence.md#evidence) gives a connected graph
at 50 µm (21,418 edges). Independent calculation errors ≤3.34e-16
(Marklab) and ≤1.12e-16 (Squidpy 1.8.3). Limit `512 eps64 (1+abs(reference))`. [Reference environment](categorical-cooccurrence.md#evidence).

```bash
target/spatial-reference-venv/bin/python \
  examples/public-cohorts/validate_squidpy_centrality.py \
  ../schurch-source ../centrality-validation
```
