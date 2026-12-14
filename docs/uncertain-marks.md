# Classification uncertainty in spatial mark interactions

`marklab bayes fit-uncertain-multitype-mark` takes one spatial pattern whose class labels
are probability vectors. It reports class composition, expected class-pair masses and
mark-interaction estimates, and how much of their uncertainty comes from the classifier.
Research tier; needs the [Python environment](python-backends.md).

```sh
marklab bayes fit-uncertain-multitype-mark \
  --input examples/uncertain-marks.json --out out/uncertain-marks.json
```

## Input

| Field | Meaning |
|---|---|
| `pattern_id` | One observed field in one coordinate frame |
| `type_ids` | Ordered class IDs; the first is the reference class |
| `radius_um` | Neighborhood radius; points within it are neighbors. No boundary correction |
| `points` | `point_id`, `x_um`, `y_um` |
| `classifier` | `method` (`single`, `ensemble`, `mc_dropout`), `calibration_status` (`unverified`, `externally_calibrated`) and `provenance`; recorded, not verified |
| `probability_draws` | Classifier fields: `draw_id`, `weight`, and for every point a `probabilities` vector in `type_ids` order. One draw is one coherent realization over the whole field (one ensemble member or dropout mask), not outputs sampled independently per cell |
| `settings`, `limits` | Optional; see the [example](../examples/uncertain-marks.json) |

## Method

For each classifier field, Marklab samples complete label configurations (at most 128 in
total). For each one it fits, by pseudolikelihood with a Laplace approximation and
zero-mean normal priors,

```text
logit(type_i = k | neighbor labels) = intercept_k + Σ_l counts_il potential_kl
intercept_reference = 0; potential_reference,reference = 0; potential_kl = potential_lk
```

The result is the weighted mixture of these fits. The class probabilities are not updated.

## Output

| Field | Meaning |
|---|---|
| `composition` | Expected class counts and proportions; variance split into label sampling and classifier disagreement |
| `soft_pairs` | Expected directed class-pair masses and same-class edge fraction |
| `pair_affinities` | Cross-type potential minus mean same-type potential: mixture mean, 95% interval, probability of a positive contrast |
| `within_spatial_variance`, `between_label_variance` | Variance from the conditional fits and from uncertain labels; `total_variance` is their sum |
| `label_monte_carlo_se_mean` | Monte Carlo error from the sampled labels |
| `type_coexistence_probability` | Probability that both types occur in the field; low means weak class support |
| `hard_label_baseline` | The same model fitted to argmax labels |

## Evidence

On a binary six-point model the Laplace mean and variance met 0.03 absolute and 10%
relative tolerances against Gauss–Hermite integration (`tests/python/test_uncertain_marks.py`).
On 64 ORION tissue tiles with nine class probabilities each, 33.4% of the MUC–TUM affinity
variance came from uncertain labels. To repeat that run:

```sh
python examples/public-cohorts/prepare_uncertain_marks_orion.py --input CRC01.npz > orion.json
marklab bayes fit-uncertain-multitype-mark --input orion.json --out orion-result.json
```

## Limits

- The command conditions on the observed locations. It fits no intensity surface.
- Intervals are approximate pseudoposterior intervals (`fit_state: "approximate_only"`);
  their coverage is not demonstrated. With no edges the result is `prior_only_no_edges`.
- Only class-assignment uncertainty is propagated, not missed objects, segmentation error
  or an overconfident classifier. The ORION tile probabilities were not checked for
  calibration.
- It needs full probability vectors. One confidence score per cell is not enough.
