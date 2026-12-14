# Marklab specification

Exact definitions for the marked-pattern and multimodal engines and for conventions that
several workflows share. Workflows with their own document under `docs/` are defined there.

## Scope

The marked-pattern engine measures how a label (yes/no or a probability) is arranged across
cells whose positions are fixed. It tests against shuffled labels. Other workflows use other
nulls: classical tests simulate locations, pathology spatial studies condition on a fitted
intensity, and cohort tests permute patients.

A result describes one tissue section. It does not show clonality, track cells between
sections, or determine treatment response or molecular MMR status. The `spectrum` and
`classifier` commands are not spatial and are not a clinical test.

## Result documents

- The format is 0.5 and is not configurable. The reader rejects every other version with
  `UnsupportedFormatVersion`. There is no converter for 0.2 to 0.4.
- Top level: `format_version`, `provenance`, `analysis` (`kind` plus `result`). Kinds:
  `marked_pattern`, `multimodal`, `marked_prepost`, `multimodal_prepost`. Fields are listed in
  [result format 0.5](docs/result-format-0.5.md).
- An optional analysis is `available`, `disabled`, `not_applicable` or `insufficient_data`.
  Computation and I/O failures are errors, not states.
- A run writes into a temporary sibling directory and renames it into place on success. It
  rejects a target that is non-empty or a symbolic link. A failed run leaves nothing.
- JSON numbers round-trip bit-exactly (serde_json `float_roundtrip`).

## Marked-pattern statistics

**QC fractions.** The denominator is all cells inside the tumor mask. `valid_tumor_fraction`,
`valid_ihc_fraction` and `internal_control_valid_fraction` each count one validity flag.
`valid_mask_fraction` is the fraction kept after all filters. A fraction is absent when its
column is missing. A zero denominator is an input error.

**Mark-pair covariance.** The mean of `(m_i - p_hat) * (m_j - p_hat)` over the cell pairs in a
distance bin. It is not the point-process `g(r)`. A bin with no pairs has `pair_count = 0` and
`covariance = null` and is excluded from inference.

**Component modes.** `pooled` emits pooled endpoints only. `separate` emits component
summaries only. `both` emits both. `auto` selects `both` when there are several components and
the largest holds less than 80% of the cells, otherwise `pooled`. A component whose strata are
all mark-homogeneous has no p-value.

**Multiscale residual.** A heuristic with three parts: the mean squared difference between
each raster cell and its horizontal and vertical neighbors, the variance across 2x2 block
means relative to total raster variance, and a normalized residual share. Residual territories
are circular neighborhoods of marked cells whose binomial standardized residual exceeds
`min_territory_z`, after greedy overlap suppression, with
`radius_um = sqrt(2) * analysis_scale_um`.

**Periodogram.** Rasterize centered marks, apply one separable Hann taper, compute one 2-D
FFT. Annulus width is `1 / (max(raster_width, raster_height) * cell_size_um)`. Power is
averaged over the modes in each nonempty annulus; `spectrum.low_k_shells` sets how many of the
lowest nonempty shells are averaged. Unavailable when the tapered field has no finite positive
energy.

**Gridding diagnostic.** Compares a direct Fourier sum at the original cell coordinates with
the FFT at bin coordinates, for a binary mark, using the same Hann weights, Fourier bins and
shell normalization. A relative difference above 25% raises a warning. The threshold is a
guide, not a calibrated test.

**Graph Fourier bands.** Numerically unresolved eigenspaces stay together. An eigenspace that
intersects one band edge is assigned to that edge; one that intersects several is rejected.
Observed and permuted band energies use the same membership.

**Anisotropy.** Every observed and randomized run is divided by the median of the other runs
at each mode. The frequency tensor is normalized before the eigenvalue floor is applied. An
undefined tensor makes anisotropy unavailable.

**`xi_um`.** The wavelength of the selected spectral peak. It is not a correlation-decay
length and has no confidence interval. `xi_resolution` records whether the peak lies inside
the eligible range or at its edge.

## Multimodal and pre/post statistics

**Cross-interaction curves.** Every configured distance bin is kept. A bin with no geometric
pair is null and ineligible. A bin with pairs but none carrying the requested labels is an
observed zero. `p_global` and the bounds come from the ERL envelope over the eligible count
curves.

**Pre/post axes.** Two axis values match when `|a-b| <= 1e-12 + 1e-12 * max(|a|, |b|)`.
Otherwise the result reports an axis mismatch.

## Shared statistics

**Categorical co-occurrence.** Counts ordered pairs of distinct cells within each radius,
boundary included. With class-pair count `C_ab`, total directed count `T` and edge-incidence
marginals `D_a`, `D_b`, the score is `C_ab T / (D_a D_b)`. Unavailable when a marginal is zero.
[Details](docs/categorical-cooccurrence.md).

**Categorical enrichment.** One fixed radius graph and one global fixed-count permutation
stratum. Exact edge-indicator moments are reported separately from the Monte Carlo z-score and
one-sided p-value. [Details](docs/categorical-enrichment.md).

**Group centrality.** On an unweighted undirected radius graph. Group degree is the number of
distinct outside neighbors divided by the number of outside nodes. Group closeness is that
outside-node count divided by the sum of shortest distances from the group to reachable
outside nodes (NetworkX convention); it can exceed one on a disconnected graph.
[Details](docs/group-centrality.md).

**Moran's I and Geary's C.** With `S0 = sum(w_ij)` and `D = sum((x_i - mean(x))^2)`:

```text
I = n / S0 * sum(w_ij (x_i - mean(x)) (x_j - mean(x))) / D
C = (n - 1) / (2 S0) * sum(w_ij (x_i - x_j)^2) / D
```

Both require `S0 > 0` and `D > 0`. The weight policies `binary_symmetric` and
`row_standardized` reject isolated rows. `binary_symmetric_including_isolates` keeps them in
`n`, the mean and the variance, with zero weights. A channel with no edges reports
`no_spatial_edges`. [Details](docs/public-api.md#spatial-autocorrelation-weights).

**Kernel pair correlation.** When the normalization is positive and no pair falls in the
kernel support, the estimate is zero (status `no_pairs_in_kernel_support`), not unavailable.

**Translation edge correction.** A displacement `h` is weighted by the reciprocal area of
`W intersect (W + h)`. For one axis-aligned rectangle without holes that area is
`max(0, width - |h_x|) * max(0, height - |h_y|)`; other windows use a polygon intersection.

**Covariance.** Unweighted covariance uses the sample `n - 1` definition. With caller-supplied
reliability weights it uses the effective-weight denominator.

**SPDE factor convergence.** A fit is accepted only when the state is finite and the raw
gradient infinity norm is at most `2e-4`. L-BFGS-B runs with `ftol = 10 * eps64` and
`gtol = 1e-7`. [Details](docs/python-backends.md#adaptive-spde-convergence).

## Inference

**ERL global envelopes** match CRAN GET 1.0-7 `type="erl"`. The observed curve is ranked with
all `B` permutations, pointwise ties take average ranks, two-sided ranks are
`min(r, N + 1 - r)`, and rank vectors are compared lexicographically. Requires
`(B + 1) * alpha >= 1`.

**Scalar tests** use inclusive ties and the plus-one correction.

- One-sided high: low-k excess, anisotropy, block-mean variance fraction, territory count.
- Equal-tail two-sided: `xi_um` and the fitted low-k exponent. Requires `B + 1 >= 2 / alpha`.

**Whitening.** Each of the `B + 1` spectrum curves is divided by the shellwise median of the
other `B` curves.

**Validity.** The rank tests are exact under uniform random labeling with fixed strata and
counts. The seeded shuffle is pseudorandom, so the guarantee does not hold literally.

**Stratified null.** With `[permutation].stratified = true` the stratified null is primary and
an unstratified null runs as a sensitivity analysis. The result is flagged as confounded when
the unstratified low-k endpoint is significant at `family_wise_alpha` and the stratified one is
not. If every stratum is mark-homogeneous, no spectrum p-value is emitted. Both summaries are
in `spectrum_null_sensitivity`.

**Interpretable scale.** `analysis_effective_length_um` is the equivalent-area diameter of the
tumor mask, `sqrt(4 * area_um2 / pi)`, or the bounding-box diagonal of the cells when there is
no mask length. The maximum interpretable scale is
`largest_interpretable_scale_fraction * analysis_effective_length_um`. Spectrum shells
(wavelength `2*pi/k`), covariance bins and residual scales beyond it are reported with
`inference_eligible: false` and do not affect inference.

## Configuration 0.2

[`examples/config.toml`](examples/config.toml) is the authoritative example. Unknown keys are
rejected with their field path. Sections: `[analysis]`, `[validation]`, `[spectrum]`,
`[periodogram]`, `[multiscale_residual]`, `[permutation]`, `[inference]`, `[diagnostics]`,
`[performance]`, `[output]`, plus registration, neighborhood and comparison controls.

- `performance.memory_budget_mib` is an enforced limit on multimodal execution. The reported
  peak never exceeds it in a successful run.
- `registration.transform = "rigid"` is rotation plus translation, with no scale and no
  reflection. `"affine"` adds scale and shear.

## Smoke checks

`marklab smoke` runs the production engines on synthetic data and writes `smoke.json`. Passing
it is not calibration; see [validation methodology](docs/validation-methodology.md).

## Whole-slide images

The `wsi` feature is off by default and pins `wsi-rs` 0.9.0. Region coordinates are unsigned,
zero-based pixels relative to the requested level, without padding. Only 8-bit samples are
supported, returned as interleaved R/G/B/A bytes. Guarantees cover only the fixtures in
`tests/fixtures/wsi/manifest.json`.

## Out of scope

- Python bindings. The client in `clients/python` runs the `marklab` program.
- Cell segmentation, slide viewers, GPU decoding and model training.
- Trained graph neural networks.
- Reading 0.1 result or configuration files.
