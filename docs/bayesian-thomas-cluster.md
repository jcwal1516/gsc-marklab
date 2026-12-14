# Bayesian Thomas cluster model

`marklab bayes advanced-cluster` fits a Thomas (Neyman–Scott) cluster process to one cell
pattern per patient and pools patients through a hierarchical prior. It estimates how many
clusters there are, how many cells each holds and how wide they are. Research tier; needs
the [Python environment](python-backends.md).

```sh
marklab bayes advanced-cluster --input spec.json --out result.json
marklab bayes advanced-cluster-sbc --input sbc-spec.json --out sbc-result.json
```

The second command runs simulation-based calibration (SBC) of the same sampler.

## Model

Each pattern `j` has a rectangular window `W_j` in micrometers.

| Parameter | Meaning |
|---|---|
| `κ_j` | Parent intensity (per µm²) on `W_j` widened by `dilation_um` |
| `μ_j` | Mean number of offspring per parent |
| `σ_j` | SD of the isotropic Gaussian displacement from the parent (µm) |

Only offspring inside `W_j` are observed. The log parameters are pooled:
`(log κ_j, log μ_j, log σ_j) ~ Normal(η_p, τ_p²)`, `η_p ~ Normal(m_p, s_p²)`,
`τ_p ~ HalfNormal(h_p)`. The input sets `m_p`, `s_p` and `h_p`. Parents are sampled by
birth–death MCMC (Geyer and Møller 1994).

## Output

Format `marklab.bayesian_thomas_cluster_model`, version 1 (SBC:
`marklab.bayesian_thomas_cluster_sbc`, version 1).

- Posterior of `κ`, `μ` and `σ` per pattern, and per parameter the population median
  `exp(η_p)` and between-pattern SD `τ_p`.
- `fit_state`: `complete`, or `nonconverged` when R-hat, ESS, parent capacity or edge
  truncation misses the input's `diagnostic_policy`. `nonconvergence_reasons` says which.
- `edge_truncation_fraction`: share of offspring intensity from parents outside the widened
  window.
- Posterior predictive checks of the cell count and the mean nearest-neighbor distance.

## Evidence

- SBC, 200 replicates of the full hierarchy: all nine quantities passed rank uniformity
  (p 0.078–0.905) and 90% coverage (0.860–0.920; criterion 0.84–0.96). 165 replicates missed
  the convergence policy, so this supports calibration but does not establish it.
- spatstat.model 3.7-2 `kppm`
  ([`compare_kppm.R`](../tests/fixtures/bayesian_thomas/compare_kppm.R)), descriptive: on
  `redwood` every kppm estimate lies inside the 95% posterior interval. On three public
  B-cell spots most lie outside, and one of four fits converged with 4 × 8,000 draws.

## Limits

- Dense aggregates mix slowly. A `nonconverged` fit is for diagnosis only.
- One cluster scale, Gaussian clusters, no background cells, no covariates, rectangular
  windows. On the B-cell spots the model under-predicts close neighbors.
- Parents exist only in the widened window. A fit whose truncation share exceeds
  `maximum_edge_truncation_fraction` is non-converged.
