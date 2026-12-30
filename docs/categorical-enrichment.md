# Categorical neighborhood enrichment

```bash
marklab numerics categorical-enrichment --input request.json --out result.json
```

[Co-occurrence input](categorical-cooccurrence.md#request-and-result), format
`marklab.categorical_enrichment` v1. Replace `radii_um` with `radius_um`,
`permutations` and `seed`. Use [enrichment limits](../src/categorical_enrichment.rs).

`marklab.categorical_enrichment_result` v1 reports unordered class pairs.
`analytic_z_score` uses `analytic_null_mean` and `analytic_null_variance` (null for zero variance).
`monte_carlo` gives expected edges, observed/expected, Z, upper-tail
`(1+#{null≥observed})/(B+1)` and BH q. No depletion test. Dependent pairs limit
FDR guarantees. One global stratum ignores patients, compartments and gradients.

## Exact fixed-count null moments

For count X, M edges, `W=Σ choose(degree,2)` adjacent pairs and
`D=choose(M,2)−W` disjoint pairs, p,q,r are corresponding label probabilities.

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

[Schürch reg001_A](categorical-cooccurrence.md#evidence) at 25 µm. Squidpy matched all 190 counts.
Analytic mean, variance and Z within 2.85e-16 of rational arithmetic (limit 1e-12).
Monte Carlo Z untested. [Reference environment](categorical-cooccurrence.md#evidence).

```bash
target/spatial-reference-venv/bin/python \
  examples/public-cohorts/validate_neighborhood_enrichment.py \
  ../schurch-source ../enrichment-validation
```

## Comparison with imcRtools and SPIAT

[Prespecified comparison](../tests/fixtures/interaction_tools/compare_imcrtools_spiat.R) on
three Schürch spots, 25 µm, 9,999 permutations.

- imcRtools 1.16.0 `testInteractions(method="classic")` matched graphs, with
  statistic error ≤3.6e-15 over 1,163 ordered pairs, independent p-values within
  0.0158 (limit 0.03). No `histocat` or `patch` comparison.
- SPIAT 1.12.1 `mixing_score_summary` matched all 36 interaction counts and 33
  defined scores. SPIAT returns 0 for three undefined scores.
