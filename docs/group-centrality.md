# Group centrality on a physical-radius graph

`marklab graph group-centrality` scores how each cell group sits in a graph that joins cells
no farther apart than a radius. The three scores are Experimental ([tiers](capabilities.md)).

```bash
marklab graph group-centrality --input request.json --out result.json
```

For a group `S` in a graph with node set `V`, as in Squidpy
[`gr.centrality_scores`](https://squidpy.readthedocs.io/en/stable/api/squidpy.gr.centrality_scores.html)
and the NetworkX functions it calls:

| Score | Definition |
| --- | --- |
| `degree_centrality` | Nodes outside `S` adjacent to a member of `S`, divided by `\|V - S\|` |
| `closeness_centrality` | `\|V - S\|` divided by the sum, over outside nodes, of the shortest distance from `S` |
| `average_clustering` | Mean local clustering coefficient of the nodes in `S`; degree 0 or 1 counts as zero |

## Request and result

| Field | Meaning |
| --- | --- |
| `nodes` | `id`, `coordinates_um` as `[x, y]`, `group_id` |
| `radius_um` | Cells at most this far apart are adjacent |
| `maximum_nodes`, `maximum_candidate_pairs`, `maximum_edges`, `maximum_group_distance_work`, `maximum_clustering_wedges`, `maximum_working_bytes` | Limits; the run fails when one is too small |

The request needs at least two groups and one edge. The result
(`marklab.graph_group_centrality`, version `1`) has graph counts and one row per group.

## Evidence

On Schürch CODEX ROI `reg001_A` at 50 µm (1,107 cells, 21,418 edges, 19 groups), Marklab is
within 3.34e-16 of an independent calculation and Squidpy 1.8.3 within 1.12e-16, against a
bound of `512 * eps64 * (1 + abs(reference))`.

```bash
target/spatial-reference-venv/bin/python \
  examples/public-cohorts/validate_squidpy_centrality.py \
  ../schurch-source ../centrality-validation
```

Setup is as for [categorical co-occurrence](categorical-cooccurrence.md#evidence).

## Limits

- On a disconnected graph, closeness follows NetworkX: an unreachable node counts in
  `|V - S|` and adds zero distance, so closeness can exceed one. The public graph is
  connected and does not exercise this.
- The scores are descriptive. There is no test and no group comparison.
