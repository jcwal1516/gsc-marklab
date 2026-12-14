# Public point-pattern reference comparisons

Marklab's point-pattern estimators are checked against pinned CRAN `spatstat` packages on the
`spatstat.data` amacrine and betacells patterns, two published animal retinal recordings.
The checks cover the arithmetic of the observed estimators, not any null or patient-level
result.

```bash
R_LIBS=/path/to/library Rscript tests/fixtures/inhomogeneous_spatial/compare_spatstat.R \
  target/release/marklab \
  out/spatstat-comparison
```

The script needs R 4.5.2 and the package versions in
`tests/fixtures/inhomogeneous_spatial/reference-packages.tsv` (spatstat.explore 3.8-3,
GET 1.0-9). It writes per-case metrics and `summary.json` to the new output directory.

Every tolerance is `1e-10` and was set before any comparison: scaled error
`max |observed - reference| / max(1, |reference|)` for K and g, absolute error in µm for L.

## Homogeneous K/L agreement

16 radii from `1/80` to `16/80` of the window's short side, against `Kest` evaluated on 1,024
subdivisions of each radius interval. Worst error over both patterns:

| Correction | Scaled K error | Absolute L error (µm) |
| --- | ---: | ---: |
| border | `4.045e-16` | `2.842e-14` |
| translation | `1.492e-15` | `5.684e-14` |
| isotropic | `8.507e-15` | `8.527e-14` |

- A first run failed translation K by 1.07e-9, from cancellation in the polygon overlap of
  the window and its translate. For a single-rectangle window Marklab computes that overlap
  analytically, `max(0, w - |dx|) * max(0, h - |dy|)`. The tolerance did not change.
- The fine reference grid was adopted after directed cross-K failed on the 16 requested
  radii alone ([categorical pairs](categorical-pairs.md)). Homogeneous K also passes there.

The same run passes six inhomogeneous border K/L cases
([pathology studies](pathology-studies.md)), four directed cross-K/L cases and a GET
tied-curve fixture.

## Pair-correlation agreement

16 radii from `3/80` to `18/80` of the short side; Epanechnikov kernel with half-width `1/40`
of the short side, `r` divisor, no zero-distance correction.

| Estimator | Reference | Worst scaled error |
| --- | --- | ---: |
| Homogeneous g, translation and isotropic | `pcf.ppp` with `fast = FALSE` | `3.390e-15` |
| Directed homogeneous cross-g | R pair sums with `edge.Trans` and `edge.Ripley` weights | `1.668e-15` |
| Directed inhomogeneous cross-g | The same pair sums, given Marklab's own intensities | `1.903e-15` |

- `pcfcross` and `pcfcross.inhom` use a discretized smoother and fail the `1e-10` criterion:
  up to `1.156e-3` on the requested radii and `1.073e-6` with 1,024 subdivisions.
  `summary.json` records `package_exact_agreement_passed: false`.
- Standard-border g and cross-g have no spatstat equivalent and are not compared.
- Single-type inhomogeneous g is not compared.

## Empty-space, nearest-neighbour, and J agreement

`marklab nearest-space` uses reduced-sample F and G estimators. With a `64 x 64` probe grid,
F equals `Fest` on a mask with the same pixel centers and G equals `Gest`, exactly, at all 16
radii on both patterns. J equals the ratio `(1 - G) / (1 - F)` exactly wherever the
denominator exceeds `1e-12`. This is not a comparison with `Jest`, which cannot combine mask
probes for F with polygon boundary distances for G.
