# Retinal reference checks

`spatstat.data` amacrine and betacells, R 4.5.2,
[pinned packages](../tests/fixtures/inhomogeneous_spatial/reference-packages.tsv)
(spatstat.explore 3.8-3, GET 1.0-9). New output directory with per-case metrics
and `summary.json`. No null or patient validation.

```bash
R_LIBS=/path/to/library Rscript tests/fixtures/inhomogeneous_spatial/compare_spatstat.R \
  target/release/marklab \
  out/spatstat-comparison
```

Apply the prespecified 1e-10 tolerance to `|error|/max(1,|reference|)` for K/g, absolute µm for L.

## Homogeneous K/L agreement

`Kest` at fractions 1/80 through 16/80 of the short side, 1,024 subdivisions per interval.
Fine grid adopted after [directed cross-K](categorical-pairs.md) failed on sparse radii.
Homogeneous K passes on both grids. [Rectangle overlap](../SPEC.md#shared-statistics)
resolved translation cancellation (initial 1.07e-9) at unchanged tolerance.

| Correction | Scaled K error | Absolute L error (µm) |
| --- | ---: | ---: |
| border | `4.045e-16` | `2.842e-14` |
| translation | `1.492e-15` | `5.684e-14` |
| isotropic | `8.507e-15` | `8.527e-14` |

Also passes four directed comparisons, six [inhomogeneous cases](pathology-studies.md)
and the GET tie fixture.

## Pair-correlation agreement

3/80 through 18/80 of short side, Epanechnikov half-width 1/40, r divisor,
no zero-distance correction.

| Estimator | Reference | Worst scaled error |
| --- | --- | ---: |
| Homogeneous g, translation and isotropic | `pcf.ppp` with `fast = FALSE` | `3.390e-15` |
| Directed homogeneous cross-g | R pair sums with `edge.Trans` and `edge.Ripley` weights | `1.668e-15` |
| Directed inhomogeneous cross-g | The same pair sums, given Marklab's own intensities | `1.903e-15` |

Discretized `pcfcross` and `pcfcross.inhom` fail (1.156e-3 requested,
1.073e-6 subdivided, `package_exact_agreement_passed: false`).
No spatstat standard-border g/cross-g equivalent. Single-type inhomogeneous g untested.

## Empty-space, nearest-neighbour, and J agreement

`marklab nearest-space` reduced-sample F/G match `Fest`/`Gest` exactly on both patterns
at all 16 radii with 64×64 pixel-center probes. J equals `(1−G)/(1−F)` for
denominator >1e-12. `Jest` cannot mix mask probes and polygon boundary distances.
