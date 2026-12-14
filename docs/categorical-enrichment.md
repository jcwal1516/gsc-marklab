# Categorical neighborhood enrichment

`marklab numerics categorical-enrichment` counts edges between each pair of cell classes in a
radius graph. It asks whether labels share edges more often than when the same class counts
are reassigned at random to the same cells. It is Experimental for observed counts and exact
null moments and Research for the Monte Carlo test ([tiers](capabilities.md)).

```bash
marklab numerics categorical-enrichment --input request.json --out result.json
```

The request (`marklab.categorical_enrichment`, version `1`) has the fields of a
[co-occurrence request](categorical-cooccurrence.md#request-and-result), with `radius_um`,
`permutations` and `seed` in place of `radii_um`, and limits `maximum_input_bytes`,
`maximum_points`, `maximum_classes`, `maximum_edges`, `maximum_permutations`,
`maximum_permutation_work` and `maximum_retained_bytes`. The result
(`marklab.categorical_enrichment_result`, version `1`) has one row per unordered class pair.

| Field | Meaning |
| --- | --- |
| `analytic_null_mean`, `analytic_null_variance` | Exact moments over all label allocations |
| `analytic_z_score` | `(observed - mean) / sqrt(variance)`, a descriptor and not a p-value; `null` when the variance is zero |
| `monte_carlo` | Expected edges, observed/expected ratio, z-score, one-sided p-value `(1 + #(null >= observed)) / (B + 1)` and BH q-value |

## Exact fixed-count null moments

For one class pair, `X` is its edge count, `M` the number of edges in the graph,
`W = sum_v choose(degree(v), 2)` the number of edge pairs sharing a node, and
`D = choose(M, 2) - W` the number of disjoint edge pairs. With `p`, `q` and `r` the
probabilities that one edge, two adjacent edges and two disjoint edges carry the labels:

```text
E[X]   = M p
Var[X] = M p + 2 W q + 2 D r - (M p)^2
```

| Pair | `p` | `q` | `r` |
| --- | --- | --- | --- |
| Same class, count `a` | `(a)_2/(N)_2` | `(a)_3/(N)_3` | `(a)_4/(N)_4` |
| Classes with counts `a`, `b` | `2ab/(N)_2` | `[a(b)_2 + b(a)_2]/(N)_3` | `4(a)_2(b)_2/(N)_4` |

`(a)_j` is a falling factorial and `N` the number of cells ([Moran 1948, section 6](https://doi.org/10.1111/j.2517-6161.1948.tb00012.x)).

## Evidence

On Schürch CODEX ROI `reg001_A` (1,107 cells, 19 classes, 25 µm), the counts equal Squidpy
1.8.3 for all 190 pairs, and the exact moments and z-scores match rational arithmetic within
2.85e-16 (tolerance `1e-12`). Monte Carlo z-scores were not assessed against Squidpy.

```bash
target/spatial-reference-venv/bin/python \
  examples/public-cohorts/validate_neighborhood_enrichment.py \
  ../schurch-source ../enrichment-validation
```

## Comparison with imcRtools and SPIAT

Three Schürch spots, 25 µm, 9,999 permutations, criteria fixed beforehand ([`compare_imcrtools_spiat.R`](../tests/fixtures/interaction_tools/compare_imcrtools_spiat.R)).

- **imcRtools 1.16.0 `testInteractions` (`method = "classic"`):** identical graphs; the
  statistic agrees within 3.6e-15 for 1,163 ordered pairs; p-values from independent streams
  differ by at most 0.0158 (limit 0.03). The `histocat` and `patch` variants are not compared.
- **SPIAT 1.12.1 `mixing_score_summary`:** interaction counts are equal for 36 ordered pairs
  and mixing scores identical in the 33 defined cases. SPIAT reports 0 for the 3 undefined.

## Limits

- The null has one global stratum: no adjustment for compartments, gradients or patients.
- The p-value is one-sided and does not test depletion.
- Pair tests are dependent, so BH alone does not guarantee FDR control.
