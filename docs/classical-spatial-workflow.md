# Classical spatial workflow

`marklab classical` tests whether the cells in one section are clustered or regularly spaced,
using Ripley's K and L against complete spatial randomness (CSR). It reads the same cell
tables and keeps the same rows as `marklab analyze`, and ignores the label.

```bash
marklab classical \
  --cells cells.parquet --mask window.geojson --out out/classical \
  --r-max-um 100 --r-steps 50 --simulations 999 --seed 123456789 --alpha 0.05 \
  --memory-budget-mib 512 --max-pair-visits 100000000 --max-csr-draws 10000000
```

All arguments are required.

| Argument | Meaning |
| --- | --- |
| `--cells` | CSV or Parquet cell table, coordinates in micrometers |
| `--mask` | GeoJSON `MultiPolygon` tissue outline; invalid geometry is rejected, not repaired |
| `--r-max-um`, `--r-steps` | Radii `r_i = r_max * i / r_steps`; at most 4,096 steps |
| `--simulations`, `--seed`, `--alpha` | CSR simulations and test level; `(simulations + 1) * alpha >= 1` |
| `--memory-budget-mib`, `--max-pair-visits`, `--max-csr-draws` | Limits; the run fails when one is reached |

## Method

Let `A` be the window area, `n` the number of cells, `m(r)` the cells at least `r` from every
boundary, and `q(r)` the ordered pairs within distance `r` whose first cell is one of those
`m(r)`. The border-corrected estimators are

```text
K_border(r) = A q(r) / (n m(r))
L_border(r) = sqrt(K_border(r) / pi)
```

Under CSR, `K = pi r²` and `L = r`. Each simulation places `n` points uniformly at random
inside the outline. A global envelope test on the L curves (extreme rank lengths, ERL) uses
every radius at which the observed curve and all simulated curves are defined.

## Output

The output directory appears only when the run succeeds.

| File | Content |
| --- | --- |
| `result.json` | `marklab.classical_spatial` version 1 (not result format 0.5): curves, envelope, global p-value, status |
| `run_manifest.json` | Inputs, settings and the file list |
| `report.md` | Plain-language summary |

The status is `available`, `insufficient_points` (fewer than two cells) or
`insufficient_inference_support` (no radius is defined in every simulated curve). Undefined
values are omitted, never written as a number.

## Evidence and limits

- The observed border-corrected K and L agree with spatstat `Kest` on two public patterns
  within `1e-10` ([reference comparisons](reference-point-patterns.md)). The CSR test itself
  has no reference comparison.
- A significant result says the cells of this one section are more clustered or more regular
  than random placement in the outline. It says nothing about labels or patients.
- Two cells at the same position are an error.
