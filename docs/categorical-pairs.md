# Directed categorical pairs

`marklab project categorical-pair` measures how cells of one `histologic_compartment` level
are arranged around cells of another on one section. It reports a shell-wise mark-connection
probability and cumulative directed cross-K and cross-L, each with a random-labeling
envelope. Swapping source and target is a different analysis.

```bash
marklab project categorical-pair \
  --project out/categorical-pair-project --cells cells.csv --mask window.geojson \
  --out out/neoplastic-to-inflammatory.json \
  --source-level Neoplastic --target-level Inflammatory --radii-um 10,20,30,40 \
  --permutations 999 --seed 123456789 --alpha 0.05 \
  --memory-budget-mib 512 --max-pair-visits 100000000 \
  --max-null-pair-evaluations 99900000000
```

All arguments are needed. `--out` must be a new file; the project directory caches results.

## Estimators and test

Let `A` be the window area, `n_j` the number of target cells, `m_i(r)` the source cells at
least `r` from every boundary, and `N_ij(r)` the ordered source-to-target pairs within `r`.

```text
K_ij(r) = A N_ij(r) / (m_i(r) n_j)
L_ij(r) = sqrt(K_ij(r) / pi)
```

Under independent labeling, `K_ij(r) = pi r²` and `L_ij(r) = r`. For the shell ending at
`r`, `connection_probability` is the share of boundary-eligible ordered pairs in that shell
that run from source to target.

The null permutes labels over the fixed cell positions and keeps the level counts. Mark
connection and cross-K each get a two-sided global envelope (extreme rank lengths) at level
`--alpha`. The cross-L envelope is the transformed cross-K envelope.

## Result

The output is a `marklab.categorical-pair/2` document, not a result format 0.5 document.

| Field | Meaning |
| --- | --- |
| `curve[].connection_probability`, `lower_connection`, `upper_connection` | Shell value and envelope; `null` with status `no_pairs_in_shell` |
| `curve[].cross_k`, `cross_l`, `theoretical_cross_*`, `lower_cross_*`, `upper_cross_*` | Cumulative curves, reference and envelopes; `null` where no source center is eligible |
| `inference.connection`, `inference.cross_k` | `p_global`, `erl_depth`, `critical_depth`, `eligible_radius_count` |

## Evidence and limits

Both directions on the `spatstat.data` amacrine and betacells patterns agree with spatstat
`Kcross` (border correction): cross-K within `4.21e-16` scaled error and cross-L within
`4.27e-14` µm, against tolerances of `1e-10`. spatstat must be evaluated on a fine radius
grid; on the 17 output radii alone it differs by 2.90%–6.15%.
[Reference comparisons](reference-point-patterns.md) has the command.

- The estimator is homogeneous and border-corrected. There is no inhomogeneous cross-K.
- The comparison covers the observed curves, not the random-labeling test.
