# Learned multimodal kernel fusion

`marklab multimodal kernel-fusion` asks whether a weighted combination of feature blocks
predicts a continuous patient-level target better than equal weights or any single block,
using nested patient folds. Research tier; runs in Rust, no Python.

```sh
marklab multimodal kernel-fusion \
  --input examples/multimodal-kernel-fusion.json --out out/multimodal-kernel-fusion.json
```

| Input field | Meaning |
|---|---|
| `modalities` | `name`, `feature_names` and `kernel`: `{"kind": "linear"}` or `{"kind": "rbf", "bandwidth": 1.0}` |
| `patients` | One row per patient: `patient_id`, `target`, `outer_fold`, `inner_fold`, `features` (one vector per modality) |
| `outer_folds`, `inner_folds`, `weight_denominator`, `ridge_penalties` | Fold counts, the denominator of the simplex grid of weights, and candidate ridge penalties |
| `limits` | Ceilings on patients, features, weight candidates, work and memory |

## Method

Features are standardized on the training patients, and each kernel is centered and scaled
to unit mean diagonal there.

```text
linear: K_m(i,j) = mean_d z_m(i,d) z_m(j,d)
RBF:    K_m(i,j) = exp[-mean_d (z_m(i,d)-z_m(j,d))² / (2 bandwidth_m²)]
fusion: K = sum_m alpha_m K_m, alpha_m >= 0, sum_m alpha_m = 1
ridge:  (K_train + lambda I) a = y_train - mean(y_train)
predict: mean(y_train) + K_test,train a
```

Inner folds select the weights and the ridge penalty. The model is refit on the outer
training patients and predicts only the held-out ones. Equal weights and each single
modality are tuned on the same folds. The output gives, per model, patient predictions,
per-fold weights and penalty, and pooled held-out RMSE and MAE.

## Limits

- Checked on synthetic data only; there is no result on a tissue cohort.
- Weights come from a finite grid and are not posterior probabilities or causal importance.
- Upstream feature selection must respect the same splits.
