# Classical spatial workflow

```bash
marklab classical \
  --cells cells.parquet --mask window.geojson --out out/classical \
  --r-max-um 100 --r-steps 50 --simulations 999 --seed 123456789 --alpha 0.05 \
  --memory-budget-mib 512 --max-pair-visits 100000000 --max-csr-draws 10000000
```

All flags required. Same [cell retention](../README.md#use-your-own-data) as `analyze`.
Labels are ignored. Coincident cells, invalid MultiPolygon geometry or exceeded
limits fail validation. `r_i=r_max × i/r_steps`, ≤4,096 steps. Require `(simulations+1) × alpha ≥ 1`.

## Method

For n cells in area A, m(r) counts cells ≥r from every boundary.
q(r) counts ordered pairs within r starting at those cells.

```text
K_border(r) = A q(r) / (n m(r))
L_border(r) = sqrt(K_border(r) / pi)
```

CSR places n points uniformly in the outline (K=πr², L=r).
[ERL](../SPEC.md#inference) uses L at radii defined in every observed and simulated curve.

## Output

Success publishes `result.json` (`marklab.classical_spatial` v1, curves, envelope,
global p and status), `run_manifest.json` (inputs, settings, files) and `report.md`.
Status `available`, `insufficient_points` (<2 cells) or `insufficient_inference_support`
(no shared radius). Undefined values omitted.

## Evidence and limits

[Kest comparison](reference-point-patterns.md) covers observed K/L on two patterns
within 1e-10. The end-to-end CSR test lacks a reference. Significance concerns clustering or
regularity within one section only.
