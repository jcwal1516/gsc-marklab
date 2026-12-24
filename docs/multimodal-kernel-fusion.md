# Multimodal kernel fusion

```sh
marklab multimodal kernel-fusion \
  --input examples/multimodal-kernel-fusion.json --out out/multimodal-kernel-fusion.json
```

[Rust workflow input](../examples/multimodal-kernel-fusion.json).
One continuous target and feature vector per modality per patient.
Set inner/outer folds, simplex grid denominator, ridge penalties and resource limits.

Standardize on training patients. Average over active features only.
Center and scale kernels to unit mean diagonal on training rows.
Inactive blocks contribute zero.

```text
linear: K_m(i,j) = mean_d z_m(i,d) z_m(j,d)
RBF:    K_m(i,j) = exp[-mean_d (z_m(i,d)-z_m(j,d))² / (2 bandwidth_m²)]
fusion: K = sum_m alpha_m K_m, alpha_m >= 0, sum_m alpha_m = 1
ridge:  (K_train + lambda I) a = y_train - mean(y_train)
predict: mean(y_train) + K_test,train a
```

Inner folds choose weights and penalties. Refit on outer training patients.
Tune equal weights and each single modality on identical folds. Report patient
predictions, fold weights/penalties and pooled held-out RMSE/MAE.

Synthetic checks only. Respect folds upstream. Grid weights have no posterior
or causal interpretation.
