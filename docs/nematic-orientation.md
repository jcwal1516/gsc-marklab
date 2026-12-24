# Nematic orientation

```bash
marklab numerics nematic-orientation --input examples/nematic-orientation.json --out out.json
```

[Request](../examples/nematic-orientation.json). Use axial radians modulo π,
weighted globally, per cell and on a grid. `Q=⟨2nnᵀ−I⟩`, `Q_yy=−Q_xx`.

```text
Q_xx = weighted mean(cos(2 theta))
Q_xy = weighted mean(sin(2 theta))
S = sqrt(Q_xx^2 + Q_xy^2)
director = 0.5 atan2(Q_xy, Q_xx) modulo pi
```

Order spans balanced (0) to aligned (1). Below `minimum_resolved_order` omit
only the director. Exterior/hole crossings truncate disks.

Each square reports status. Counterclockwise doubled-phase winding ±1 gives
defect ±½. Require complete tissue support, resolved corners, wrapped steps
below ambiguity limit and near-integer winding. Fix grid origin, spacing, radii
and thresholds first. Coarse grids can miss nearby pairs. Static shape only,
no force or dynamics inference.
