# Marklab specification

[Outputs and compatibility](docs/result-format-0.5.md) · [Inputs](docs/formats.md) · [Method index](docs/capabilities.md)

## Scope

The marked-pattern null shuffles binary or probability labels at fixed locations.
[Classical CSR](docs/classical-spatial-workflow.md) simulates locations,
[pathology studies](docs/pathology-studies.md) condition on fitted intensity,
and cohorts permute patients. `spectrum` and `classifier` are nonspatial.
[Interpretation limits](README.md#what-marklab-does-not-do).

## Result documents

Stage in a sibling directory and rename on success. Reject symlinks and nonempty
destinations. Failure publishes nothing. JSON numbers round-trip bit-exactly
(`serde_json` `float_roundtrip`).

## Marked-pattern statistics

- [QC, covariance and components](docs/result-format-0.5.md#single-section-result-markedpatternresult).
- **Multiscale residual** combines mean squared horizontal/vertical neighbor differences,
  variance of 2×2 block means relative to raster variance, and normalized residual share.
  Greedily suppress overlapping marked-cell territories with binomial standardized
  residual above `min_territory_z` and `radius_um = √2 × analysis_scale_um`.
- **Periodogram** uses centered raster marks, one separable Hann taper and a 2-D FFT.
  Require finite positive energy. Average modes in annuli of width
  `1/(max(width,height) × cell_size_um)`, then average the lowest
  `spectrum.low_k_shells` nonempty annuli.
- **Gridding** compares binary-mark FFT power at bin coordinates with the direct cell
  Fourier sum using identical Hann weights, bins and normalization.
  [Warning threshold](docs/result-format-0.5.md#single-section-result-markedpatternresult).
- **Graph Fourier** keeps unresolved eigenspaces intact across permutations.
  Assign a single intersected band edge, reject multiple edges.
- **Anisotropy** whitens per mode, normalizes the frequency tensor before the
  eigenvalue floor and reports `insufficient_data` for undefined tensors.

## Shared statistics

**Moran and Geary** require `S0 = Σw_ij > 0` and `D = Σ(x_i − mean(x))² > 0`.
No edges gives `no_spatial_edges`. [Isolates](docs/public-api.md#spatial-autocorrelation-weights).

```text
I = n / S0 * sum(w_ij (x_i - mean(x)) (x_j - mean(x))) / D
C = (n - 1) / (2 S0) * sum(w_ij (x_i - x_j)^2) / D
```

- Pair correlation gives `g=0` for positive normalization and empty kernel support (`no_pairs_in_kernel_support`).
- Translation weight is reciprocal overlap area of `W` and `W+h`. For a hole-free
  axis-aligned rectangle use `max(0,width−|h_x|) × max(0,height−|h_y|)`,
  otherwise polygon intersection.
- Sample covariance divides by `n−1`, reliability-weighted covariance by effective weight.
- [Co-occurrence](docs/categorical-cooccurrence.md) · [Enrichment](docs/categorical-enrichment.md) ·
  [Centrality](docs/group-centrality.md) · [SPDE convergence](docs/python-backends.md#adaptive-spde-convergence)

## Inference

- ERL ([GET 1.0-7 oracle](src/inference/tests.rs), `type="erl"`) ranks observation and `B` permutations jointly.
  Average pointwise ties, take `min(r,N+1−r)` for two tails and compare rank vectors
  lexicographically. Require `N = B+1 ≥ 1/alpha`.
- Scalar tests include ties and add one. Upper tail for low-k excess, anisotropy,
  block-mean variance fraction and territory count. Equal tails for `xi_um` and
  low-k exponent require `N ≥ 2/alpha`.
- Whiten each spectrum by the shellwise median of all other runs.
- Exact ranks assume uniform labeling given fixed counts and strata. Seeded shuffles
  approximate this. With `permutation.stratified=true` the stratified test is primary.
  [Sensitivity and scale cutoffs](docs/result-format-0.5.md#single-section-result-markedpatternresult).

## Configuration 0.2

[Sections and defaults](examples/config.toml) · [Multimodal controls](examples/multimodal_config.toml).
Unknown keys fail with field paths. Multimodal peak must fit `performance.memory_budget_mib`.
Rigid registration allows rotation and translation only. Affine adds scale and shear.

## Smoke checks

[`marklab smoke`](docs/validation-methodology.md#smoke-suite) checks synthetic outcomes.
Calibration runs separately.

## Whole-slide images

Optional `wsi` uses unsigned zero-based level-relative pixels without padding.
Only 8-bit interleaved RGBA. Guarantees cover [fixtures](tests/fixtures/wsi/manifest.json)
only. [Decoder and validation](docs/formats.md#public-image-check).

## Out of scope

Python bindings (the client calls the CLI), slide viewers, GPU decoding,
trained graph neural networks and 0.1 configurations.
