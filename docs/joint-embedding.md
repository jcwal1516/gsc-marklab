# Paired feature representations

`marklab multimodal joint-embedding` learns a shared linear representation of two paired
numeric views of the same observations. In nested group folds it then compares that
representation with the original features for predicting a continuous outcome. Research
tier; needs the [Python environment](python-backends.md).

| Command | Result |
|---|---|
| `fit` | Reusable projections and training normalization |
| `transform` | First-view, second-view and shared vectors per observation, and group means |
| `evaluate` | Held-out prediction error of seven predictors |

```sh
marklab multimodal joint-embedding evaluate \
  --input examples/joint-embedding.json --out out/joint-evaluation.json
marklab multimodal joint-embedding fit --input fit.json --out model.json
marklab multimodal joint-embedding transform \
  --model model.json --input new-rows.json --out vectors.json
```

## Input

| Field | Meaning |
|---|---|
| `views.first`, `views.second` | `name`, ordered `feature_names`, `provenance` |
| `rows` | `id`, `group_id` (the independent unit, such as a specimen), and complete numeric arrays `first` and `second` in feature order |
| `settings` | `dimensions` (default 8, range 1–32), `seed` (0), `maximum_iterations` (1000) |
| `evaluation` | `evaluate` only: `target_name`, `target_unit`, `outer_folds`, `inner_folds`, `ridge_penalties`, and per group `group_id`, `target`, `outer_fold`, `inner_fold` |
| `limits` | Optional memory and work ceilings |

`fit` takes `views`, `rows`, `settings` and `limits`. `transform` takes `views`, `rows` and
`limits`, plus the `fit` result as `--model`. A fit needs at least `max(4, dimensions + 1)`
groups. Features that are constant in training are left out and listed in
`inactive_features`.

## Method

Each row has weight `1/(G n_g)` for `G` groups and `n_g` rows in its group, so a group's
influence does not grow with its row count. Each view is standardized on training data and
mapped linearly to `z_first` and `z_second`. The objective, after
[VICReg](https://arxiv.org/abs/2105.04906), is `25 agreement + 25 variance + covariance`:

- agreement: weighted mean squared difference between `z_first` and `z_second`;
- variance: penalty on coordinate SDs below one, with SD `sqrt(variance + 1e-4)`;
- covariance: squared off-diagonal covariances, divided by the dimension.

The shared vector is `(z_first + z_second)/2`. A collapsed or rank-deficient fit is an
error.

`evaluate` refits normalization and the representation inside every training split, pools
to one vector per group, and fits ridge models with penalties chosen in the inner folds.
The seven predictors are the first view, the second view, their concatenation, the shared
representation, original plus shared features, linear
[kernel fusion](multimodal-kernel-fusion.md) and the training mean. RMSE and MAE count each
group once.

## Evidence

On [real ORION measurements](validation-joint-embedding-orion.md) from 39 participants, the
shared representation did not beat concatenation; adding it changed RMSE by about 0.36%.

## Limits

- No benefit over the original features has been shown on real data.
- Errors are point estimates for the supplied folds, without intervals or tests.
- Fitting a representation on the whole study and then cross-validating it leaks. Learned
  upstream features must respect the same splits.
- Vectors from independent fits do not share axes.
- The command does not infer pairing, register coordinates or build neighborhoods.
