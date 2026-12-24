# Bayesian Thomas cluster model

[Python setup](python-backends.md). One rectangular pattern per patient.

```sh
marklab bayes advanced-cluster --input spec.json --out result.json
marklab bayes advanced-cluster-sbc --input sbc-spec.json --out sbc-result.json
```

## Model

Thomas (Neyman–Scott) process. Parents have intensity κ/µm² in the window widened
by `dilation_um`. Mean offspring μ, isotropic Gaussian displacement SD σ µm.
Observe only original-window offspring. Each log parameter p pools independently under
`log p_j ~ Normal(η_p,τ_p²)`, `η_p ~ Normal(m_p,s_p²)`, `τ_p ~ HalfNormal(h_p)`.
Supply m,s,h. Birth–death MCMC (Geyer and Møller 1994).

## Output

`marklab.bayesian_thomas_cluster_model` and `marklab.bayesian_thomas_cluster_sbc` v1.
Pattern posteriors, population median exp(η), between-pattern SD τ and predictive
checks for counts and mean nearest-neighbor distances.

`fit_state` becomes `nonconverged` (diagnostic only) on R-hat, ESS, parent capacity
or truncation failures. See `nonconvergence_reasons`. `edge_truncation_fraction`
measures omitted outside-parent intensity against `maximum_edge_truncation_fraction`.

## Evidence

- 200 hierarchical SBC replicates, nine quantities passed rank uniformity
  (p 0.078–0.905) and 90% coverage (0.860–0.920 vs 0.84–0.96).
  Ranks include 165 nonconverged fits, so calibration remains uncertain.
- [spatstat.model 3.7-2 kppm](../tests/fixtures/bayesian_thomas/compare_kppm.R) estimates fell
  inside 95% intervals on redwood, mostly outside on three B-cell spots.
  One of four B-cell fits (three single-spot, one joint) converged at 4×8,000 draws. Dense aggregates mix slowly.
  Single Gaussian scale, no background or covariates. Underpredicts close B-cell neighbors.
