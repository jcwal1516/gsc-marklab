# Paired feature representations

`marklab multimodal joint-embedding` learns a shared representation of **two paired numeric
views**. The views can be spatial descriptors, sensor measurements, image features, spectra,
or other complete feature vectors. Observation IDs declare the pairing; `group_id` declares
the independent sampling unit, such as a specimen, animal, plot, acquisition, or spatial block.
The method does not infer pairing, register coordinates, extract images, or construct spatial
neighborhoods. Choose the groups large enough to contain dependencies relevant to the study.

Three commands complete the workflow:

| Command | Result |
|---|---|
| `fit` | Reusable group-balanced linear projections, training normalization and diagnostics |
| `transform` | Per-observation first-view, second-view and shared vectors; group-mean shared vectors |
| `evaluate` | Continuous-outcome prediction compared with original features in nested group folds |

These commands use Marklab's existing pinned Python/JAX/SciPy worker environment on CPU. Follow
[Python backend setup](python-backends.md) and set `MARKLAB_RUNTIME_ROOT` and `MARKLAB_PYTHON`
to absolute paths. No additional dependency or model download is required.

## Run the example

The [complete example](../examples/joint-embedding.json) contains 24 synthetic plots, unequal
numbers of paired observations, two three-feature views, and a continuous group outcome. It
illustrates the file contract; it is not an environmental dataset or real-data validation.

```sh
marklab multimodal joint-embedding evaluate \
  --input examples/joint-embedding.json --out out/joint-evaluation.json
```

For fitting and transformation, prepare files containing only the fields those operations use.
This example preserves the source and creates new files exclusively:

```sh
"$MARKLAB_PYTHON" - <<'PY'
import json
from pathlib import Path

source = json.loads(Path("examples/joint-embedding.json").read_text())
Path("out").mkdir(exist_ok=True)
fit = {key: source[key] for key in ("views", "rows", "settings", "limits")}
transform = {key: source[key] for key in ("views", "rows", "limits")}
for name, value in (("joint-fit-input.json", fit), ("joint-transform-input.json", transform)):
    with (Path("out") / name).open("x") as stream:
        json.dump(value, stream, allow_nan=False)
PY

marklab multimodal joint-embedding fit \
  --input out/joint-fit-input.json --out out/joint-model.json

marklab multimodal joint-embedding transform \
  --model out/joint-model.json --input out/joint-transform-input.json \
  --out out/joint-vectors.json
```

The example transforms the training rows to show model reuse. In use, pass new observations
with the same feature schema and preparation. `transform` never recomputes normalization or
fits weights. Each command accepts `--timeout-seconds` (default 300, range 1–3600). Existing
outputs, including symlinks, are rejected. Publication uses the existing exclusive atomic
JSON writer; failed validation, execution or serialization does not publish a partial result.

## Input contract

All commands take strict JSON with `views` and `rows`, and optionally `limits`. `fit` also
accepts `settings`. `evaluate` accepts `settings` and requires `evaluation`. Unknown fields
are rejected. `transform` takes the complete `fit` result as its separate `--model` file.

`views` has exactly `first` and `second`. Each contains:

| Field | Contract |
|---|---|
| `name` | Distinct, nonempty view name |
| `feature_names` | Ordered list of unique feature names within that view |
| `provenance` | JSON object describing feature generation, units, normalization and any upstream model |

The model retains this metadata. Transformation requires exact equality, including feature
order and provenance. No model is deserialized with pickle or executable code. Provenance is a
producer declaration; matching declarations cannot prove that the supplied measurements were
prepared correctly.

Each row has exactly `id`, `group_id`, `first`, and `second`. IDs are unique across rows;
groups may contain different numbers of rows. The two numeric arrays follow their view's
feature order. Values must be finite, have magnitude at most `1e100`, and contain no missing
entries. There is no automatic imputation or positional join between independent tables.
Identifiers must be nonempty, at most 255 UTF-8 bytes, without surrounding whitespace, and free
of control characters; an invalid identifier is rejected, never trimmed or truncated.
Rows and groups are processed in canonical ID order, so reordering input rows does not change
the fitted numerical model. The request identity still records the actual submitted request.

`settings` may contain:

| Setting | Default | Accepted range |
|---|---:|---|
| `dimensions` | 8 | 1–32; no greater than the varying-feature count of either training view |
| `seed` | 0 | Integer 0–4294967295 |
| `maximum_iterations` | 1000 | Integer 10–5000 per representation fit |

Every fit requires at least `max(4, dimensions + 1)` independent groups. Evaluation applies
this requirement to its smallest inner training split. Choose a small dimension when the
group count is small; having many observations from one group does not create independent
replication. A training feature is inactive when every value lies within `1e-12 × max |x|`
of its weighted training mean, a rule relative to the feature's own magnitude and so
independent of its unit. It is left out of the representation
fit, receives zero weights, stays `false` in the model's `active` mask and contributes zero
during transformation. Fit diagnostics list such features by view in `inactive_features`.
In evaluation, each outer fold's ridge selections likewise list features that are constant
across its training groups (joint coordinates as `joint_<k>`) and leave them out of the ridge
fit. The key is absent when nothing is inactive. A ridge fit with no active feature is not an
error: it predicts the training mean, the intercept-only null model. A representation fit has
no null model, so a view with fewer active features than `dimensions` on a training split
remains an error.

## Learning and pooling

For `G` training groups and `n_g` rows in group `g`, each row has weight `1/(G n_g)`.
Training means, population variances, and the learning objective all use these weights. Thus,
replicating the observations within one group does not increase that group's influence.
Each view is standardized separately using training data. Two linear maps produce vectors
`z_first` and `z_second` with the declared dimension.

The fixed VICReg-style objective is `25 agreement + 25 variance + covariance`:

- Agreement is the weighted mean squared difference between corresponding vectors, averaged
  over coordinates.
- Variance penalizes coordinate standard deviations below one, averaging both views and
  coordinates; standard deviations use `sqrt(weighted population variance + 1e-4)`.
- Covariance penalizes squared off-diagonal entries of each weighted population covariance,
  summed across views and divided by the embedding dimension.

This adapts [VICReg](https://arxiv.org/abs/2105.04906) to declared paired views and independent
groups. It uses population moments, unlike the sample moments in the earlier synthetic pilot.
L-BFGS uses automatic gradients, seeded initialization and a bounded objective-evaluation
count. Nonconvergence, non-finite calculations, coordinate SD below 0.1, or minimum embedding
covariance eigenvalue below `1e-8` causes failure. Convergence does not establish a global
optimum or biologically meaningful agreement.

The shared vector is `(z_first + z_second)/2`. `transform.rows` retains both separate vectors
as well as this average. `transform.groups` contains the arithmetic mean of shared vectors
within each group. Group IDs and row IDs remain attached, allowing callers to join vectors
back to coordinates or other measurements. Vector axes are specific to a fitted model;
coordinates from independent fits must not be concatenated as a common embedding space.

## Honest prediction comparison

`evaluation` declares `target_name`, `target_unit`, `outer_folds`, `inner_folds`, increasing
positive `ridge_penalties`, and a `groups` list. Each group appears exactly once with
`group_id`, `target`, `outer_fold`, and `inner_fold`. Fold indices start at zero. The group
list must exactly match the rows, with nonempty validation/test folds. Each fold count must
be 2–10; supply 1–16 ridge penalties between `1e-8` and `1e8`.

Within every inner training split, Marklab refits normalization and the unsupervised
representation, then pools observations to one vector per group. It fits standardized ridge
models and chooses penalties using the inner validation groups. The representation settings
are fixed by the supplied design, not tuned against outer results. Each selected procedure is
refit on its outer training groups and predicts only its held-out groups. Targets never enter
representation fitting. All reported errors count each independent group once.

The seven comparisons are first view, second view, concatenation, shared representation,
original plus shared features, learned linear kernel fusion, and the training-target mean.
Linear kernel fusion uses training-centered unit-trace kernels and selects first-view weights
from `0, 0.25, 0.5, 0.75, 1` inside the same inner folds. It uses the same mathematical
conventions as the [existing kernel-fusion workflow](multimodal-kernel-fusion.md), implemented
within this worker to keep the nested representation/evaluation flow together.

Read each model's RMSE, MAE, and held-out group predictions, plus fold selections and optimizer
diagnostics. These are point estimates for the supplied folds. The command does not provide
prediction intervals, hypothesis tests, calibrated classification or a saved outcome regressor.
Use `fit`/`transform` for reusable **representations**. Do not fit a representation on an entire
study and then treat cross-validation of those fixed features as evaluation of the complete
learning procedure. Upstream learned feature preparation must also respect the splits, or
come from a genuinely independent training dataset.

## Bounds and evidence

Input and model files are each limited to 16 MiB. The workflow accepts at most 100000 rows,
10000 groups, 4096 features per view, one million input values and 65536 projection parameters.
The compact worker output is limited to 16 MiB and checked by a conservative admission estimate;
transform large datasets in separate calls using the same fitted model.

Optional `limits` contains `maximum_memory_mib` (default 512, range 1–4096) and
`maximum_work_units` (default 50000000000, range 1–2000000000000). Work admission includes the
declared optimizer ceiling for every nested fit and the ridge candidate calculations.
Memory admission estimates numeric arrays, optimizer state, output serialization and a 128 MiB
runtime allowance. It is not an OS-enforced RSS limit. Result `resources` reports these estimates;
oversized requests fail before optimization or transformation. Seeds are reproducible within
the same pinned implementation and numerical environment, not guaranteed bitwise across platforms.

The implementation has weighted-loss and gradient oracles, SVD/primal ridge and kernel
oracles, unequal-group and row-order checks, held-out feature/target isolation checks, and CLI
fit/transform/evaluation tests through the pinned backend. The scientific evidence tier remains
**Research**. Shared representations can discard information unique to one view; compare the
original-feature baselines. The synthetic pilot does not establish benefit on real spatial
datasets, superiority to CCA, causal structure, or calibrated inferential validity. Existing
spatial statistics and probabilistic workflows remain separate tools for those questions.

An [executed real ORION check](validation-joint-embedding-orion.md) used 40 sections from 39
participants. The initial three-dimensional fit failed the rank guard; an amended one-dimensional
workflow completed evaluation and saved-model application. The shared representation did not beat
concatenation, and adding it changed RMSE by only about 0.36%. This is real-data execution evidence,
not demonstrated predictive benefit or a change in scientific maturity.
