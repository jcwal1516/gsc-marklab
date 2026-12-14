# Nematic orientation and half-defect screening

`marklab numerics nematic-orientation` measures how well cell or nuclear axes align (globally,
around each cell and on a regular grid) and screens the grid for `+1/2` and `-1/2` nematic
defects. It describes static shape and infers no forces or dynamics.

```bash
marklab numerics nematic-orientation --input examples/nematic-orientation.json --out out.json
```

```text
Q_xx = weighted mean(cos(2 theta))
Q_xy = weighted mean(sin(2 theta))
S = sqrt(Q_xx^2 + Q_xy^2)
director = 0.5 atan2(Q_xy, Q_xx) modulo pi
```

`theta` is a cell's axis in radians; `theta` and `theta + pi` are the same axis. `S` runs
from 0 for balanced directions to 1 for perfect alignment. Around each grid square, a
doubled-phase winding of `+1` or `-1` is a `+1/2` or `-1/2` defect.

| Request field | Meaning |
| --- | --- |
| `orientation_source`, `weight_name` | Names of the measured axis and the weighting |
| `window`, `cells` | GeoJSON `MultiPolygon`; cells with `x_um`, `y_um`, `orientation_rad`, `weight` |
| `local`, `field` | Radius for per-cell estimates; grid origin, spacing, dimensions and support radius |
| `minimum_resolved_order`, `defects`, `limits` | Order below which a director is omitted; defect thresholds; resource maxima |

The result has global, per-cell and grid estimates, defect counts and a status for every grid
square. Defects count only where support is inside the tissue and all corners are resolved.

## Limits

- Grid origin, spacing, support radius and thresholds change the result. Fix them in advance.
- A coarse grid can miss paired or closely spaced defects.
