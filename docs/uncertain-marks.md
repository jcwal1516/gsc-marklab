# Classification uncertainty

[Python setup](python-backends.md) · [Input and limits](../examples/uncertain-marks.json)

```sh
marklab bayes fit-uncertain-multitype-mark \
  --input examples/uncertain-marks.json --out out/uncertain-marks.json
```

One fixed pattern, no intensity fit or edge correction. First type is reference.
Neighbors within `radius_um`. Each weighted `probability_draws` entry covers every
point with full vectors in `type_ids` order from one coherent realization.
Declare `single`, `ensemble` or `mc_dropout`, `calibration_status` (`unverified` or
`externally_calibrated`) and provenance. Marklab does not verify those claims.

## Method

Sample ≤128 complete label configurations total. Fit each by pseudolikelihood
with zero-mean normal priors and Laplace approximation.

```text
score_ik = intercept_k + Σ_l counts_il potential_kl
P(type_i = k | neighbor labels) = softmax(score_i)_k
intercept_reference = 0; potential_reference,reference = 0; potential_kl = potential_lk
```

Mix fits by weight without updating classifier probabilities. Compare
`hard_label_baseline` (argmax). `composition` splits count/proportion variance
between label sampling and classifier disagreement. `soft_pairs` gives expected directed
masses and same-class edge share.

`pair_affinities` compares cross-type potential with mean same-type potential
(mean, 95% interval, probability positive). `total_variance` adds `within_spatial_variance`
and `between_label_variance`. Check `label_monte_carlo_se_mean` and
`type_coexistence_probability` for sampling error and weak support.

## Evidence

[Six-point binary oracle](../tests/python/test_uncertain_marks.py) passed Gauss–Hermite
mean/variance tolerances 0.03 absolute and 10% relative.
Across 64 ORION tiles × nine classes, uncertain labels contributed 33.4% of MUC–TUM variance.

```sh
python examples/public-cohorts/prepare_uncertain_marks_orion.py --input CRC01.npz > orion.json
marklab bayes fit-uncertain-multitype-mark --input orion.json --out orion-result.json
```

`approximate_only` pseudoposterior intervals lack coverage validation.
No edges gives `prior_only_no_edges`. Excludes segmentation, missed objects and
classifier overconfidence. ORION calibration unchecked.
