# Paired features

[Python setup](python-backends.md) · [Evaluation schema](../examples/joint-embedding.json)

```sh
marklab multimodal joint-embedding evaluate \
  --input examples/joint-embedding.json --out out/joint-evaluation.json
marklab multimodal joint-embedding fit --input fit.json --out model.json
marklab multimodal joint-embedding transform \
  --model model.json --input new-rows.json --out vectors.json
```

## Input

Supply paired, registered numeric views with ordered features and provenance,
complete rows and independent `group_id`. Build neighborhoods upstream. Optional
memory/work limits.

- `fit` saves training normalization and linear projections. Defaults are 8 dimensions
  (1–32), seed 0, 1,000 iterations. Require ≥max(4, dimensions+1) groups.
  Exclude training constants (`inactive_features`). Collapse or rank deficiency fails.
- `transform` replaces settings with `--model`. Returns both view vectors, their
  average and group means. Separate fits have unrelated axes.
- `evaluate` adds continuous targets, named units, nested group folds and ridge penalties.

## Method

Standardize within training groups. Each of n_g rows in group g gets weight
`1/(G n_g)` for G groups. Minimize the [VICReg](https://arxiv.org/abs/2105.04906) objective of
25×weighted view MSE + 25×penalty for coordinate `√(variance+1e-4)<1` +
squared off-diagonal covariances per dimension.

Refit all preprocessing and projections within each split, including upstream learning.
Pool by group. Inner folds select ridge penalties. Compare both views separately,
concatenation, shared, original plus shared, [linear fusion](multimodal-kernel-fusion.md)
and training mean. RMSE/MAE weight each group once, without intervals or tests.

## Evidence

On [ORION](validation-joint-embedding-orion.md#results), adding shared features to concatenation
reduced RMSE by 0.36%. Benefit remains unproven.
