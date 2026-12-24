# Directed categorical pairs

```bash
marklab project categorical-pair \
  --project out/categorical-pair-project --cells cells.csv --mask window.geojson \
  --out out/neoplastic-to-inflammatory.json \
  --source-level Neoplastic --target-level Inflammatory --radii-um 10,20,30,40 \
  --permutations 999 --seed 123456789 --alpha 0.05 \
  --memory-budget-mib 512 --max-pair-visits 100000000 \
  --max-null-pair-evaluations 99900000000
```

All flags required. Use `histologic_compartment` levels, one section and new output.
The project caches each direction separately.

## Estimators and test

A = window area, n_j = target count. Of sources ≥r from every boundary,
m_i(r) counts sources and N_ij(r) counts ordered pairs within r.

```text
K_ij(r) = A N_ij(r) / (m_i(r) n_j)
L_ij(r) = sqrt(K_ij(r) / pi)
```

Homogeneous independence gives K=πr², L=r. No inhomogeneous cross-K.
`connection_probability` is the source→target fraction of eligible ordered pairs
in (previous radius,r], starting at zero.

Shuffle labels preserving locations and counts. Separate two-sided ERL envelopes for
connection and cross-K at `--alpha`. Transform K envelope for L.

## Result

[`marklab.categorical-pair/2` fields](../src/categorical_pair/types.rs). `curve[]` holds connection and cumulative cross-K/L,
references and bounds. Empty shell gives null connection (`no_pairs_in_shell`).
No eligible center gives null cross-curves. `inference.connection` and `inference.cross_k`
report `p_global`, `erl_depth`, `critical_depth` and `eligible_radius_count`.

## Evidence and limits

Against [spatstat Kcross](reference-point-patterns.md) in both directions on amacrine
and betacells, border K scaled error was ≤4.21e-16, L ≤4.27e-14 µm (limit 1e-10).
Evaluate spatstat on a fine grid. Zero plus 16 output radii differs by 2.90–6.15%.
Observed curves only.
