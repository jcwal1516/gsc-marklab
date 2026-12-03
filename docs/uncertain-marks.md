# Classification uncertainty in spatial mark interactions

`marklab bayes fit-uncertain-multitype-mark` carries supplied class probabilities into
composition summaries, expected spatial pair masses and conditional mark-interaction
estimates. It accepts arbitrary classes and one observed spatial pattern. It does not
detect objects, train or calibrate a classifier, or recover missing probability vectors
from a winning label and its confidence.

This route **conditions on observed locations**. Its spatial model is the existing symmetric
conditional multitype mark pseudolikelihood, with a Laplace approximation for each plausible
label field. It does not fit an LGCP intensity surface, a normalized joint Gibbs model, or a
fully joint posterior over locations, true classes and classifier parameters. The existing
intensity-model commands remain separate workflows.

## Run it

Configure the [existing pinned Python runtime](python-backends.md), then:

```sh
marklab bayes fit-uncertain-multitype-mark \
  --input examples/uncertain-marks.json --out out/uncertain-marks.json
```

The [runnable example](../examples/uncertain-marks.json) has two synthetic classifier fields
on twelve observations. No new dependency is needed. The worker uses pinned NumPy and SciPy,
with deterministic seeds, finite-result checks, resource admission and exclusive atomic
output publication. A failed fit is not silently omitted from the mixture.

## Input

The strict JSON object requires:

| Field | Meaning |
|---|---|
| `pattern_id` | Identity of one observed field; do not combine specimens with unrelated coordinate frames |
| `type_ids` | Ordered, unique class IDs; the first is the reference class |
| `radius_um` | Positive, nondegenerate physical neighborhood radius |
| `points` | Rows with unique `point_id`, finite `x_um`, and finite `y_um` |
| `classifier` | `method`, `calibration_status`, and a `provenance` object |
| `probability_draws` | Complete probability fields, described below |

Optional objects are `settings` and `limits`. Unknown fields are rejected. Coordinates use
micrometres, with absolute values at most `1e100`. IDs must be nonempty, at most 255 UTF-8
bytes, without surrounding whitespace, and free of control characters; an invalid ID is rejected,
never trimmed or truncated. The radius and its square must be positive; radius
is at most `1e100`. The undirected graph contains every distinct-ID pair within that radius,
including equality, and excludes self-edges. No boundary correction is applied.

`classifier.method` is `single`, `ensemble`, or `mc_dropout`. A `single` classifier has one
field; the other methods accept one or more. `calibration_status` is `unverified` or
`externally_calibrated`. Both the status and `provenance` are producer declarations, not
certificates that Marklab verified calibration. Provenance should identify the classifier,
training/calibration populations, feature preparation, and the meaning of a draw. It must
be finite JSON within 64 KiB.

Each probability draw contains:

```json
{
  "draw_id": "model-0",
  "weight": 0.5,
  "rows": [
    {"point_id": "p00", "probabilities": [0.8, 0.15, 0.05]}
  ]
}
```

The row above illustrates the shape; every actual draw must contain **every point exactly
once**, joined by ID. Vectors follow `type_ids` order, must be finite and in `[0,1]`, and must
sum to one within `1e-6`. Draw weights are positive and sum to one within the same tolerance.
Admitted rounding error is normalized. Points and draw IDs are processed canonically, so
input reordering does not change numerical results.

One draw must mean one coherent classifier realization across the entire field. For an
ensemble, export all observations under each member. For MC dropout, the producer must
preserve the intended shared model draw. Independently sampled marginal outputs for each
cell must not be presented as coherent whole-field draws. Marklab verifies identities and
shapes, but cannot verify how a producer generated its predictions.

## How uncertainty is propagated

For each classifier field, Marklab samples the requested number of complete categorical label
configurations. Labels are conditionally independent across points **given that classifier
field**. The shared field retains dependence caused by classifier disagreement. Averaging
classifier probabilities before sampling would lose that dependence.

For every sampled configuration, Marklab rebuilds the neighborhood type counts and fits:

```text
logit(type_i = k | neighbor labels) = intercept_k + Σ_l counts_il potential_kl
intercept_reference = 0; potential_reference,reference = 0
potential_kl = potential_lk
```

Free intercepts and potentials have independent zero-mean normal priors. The conditional
categorical probabilities are multiplied over points: this is a **pseudolikelihood**, not
a normalized joint distribution over the label field. The parameterization is shared with
the existing conditional multitype workers.

The normal Laplace approximation uses the optimized parameter vector and inverse analytic
Hessian. MAP optimization uses [SciPy's trust-exact solver](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustexact.html).
If the solver cannot predict further improvement, the worker can take one Newton step within
the iteration budget. The accepted fit must have a gradient norm below `1e-6`.
Optimization must converge, curvature must be positive with condition number at
most `1e12`, and all results must be finite. Identical label configurations reuse the same
fit. Configurations in which a class disappears are retained, because discarding them would
condition away part of the classification uncertainty.

Each component is normalized before mixing. Its weight is the classifier-field weight divided
by the number of label samples from that field. The spatial model does not update the supplied
classification probabilities. This is forward modular uncertainty propagation; classifier
posterior probabilities are not treated as observation likelihoods.

## Read the result

- `composition`: exact expected class counts/proportions under the supplied fields. Count
  variance is split into conditional label variance and classifier-field disagreement.
- `soft_pairs`: expected directed class-pair masses, averaging probability products **within
  each classifier field**. It also reports expected same-class edge fraction, or `null` when
  there are no edges. These are expectations, not intervals for pair counts.
- `pair_affinities`: cross-type potential minus the average same-type potential, with the
  mixture mean, central 95% interval and probability of a positive contrast.
- Each affinity splits variance into `within_spatial_variance` (average conditional-fit
  variance) and `between_label_variance` (variation in fitted means across label fields).
  `total_variance` is their sum. Intervals are quantiles of the Gaussian mixture; they are
  not averages of component intervals.
- `label_monte_carlo_se_mean` estimates computational error from the sampled labels, using
  stratified within-classifier sample variances. It excludes uncertainty from having finitely
  many classifier draws and error in the Laplace approximation. With a single nondeterministic
  label sample per classifier field, it is `null` because that error cannot be estimated.
- `type_coexistence_probability` is the supplied classifier distribution's probability that
  both types occur somewhere in the field. Low values indicate weak class support; they are
  not interaction probabilities.
- `hard_label_baseline` uses the argmax of mean class probabilities, with ties going to the
  first declared class, and fits the same spatial model and priors. It conditions on certain
  labels. Propagated intervals need not always be wider than this baseline, because the
  conditional fits themselves also change.

All results have `fit_state: "approximate_only"` and a Research claim. The intervals are
approximate pseudoposterior intervals, not demonstrated frequentist coverage or calibrated
clinical uncertainty. In a zero-edge graph the interaction result is explicitly
`prior_only_no_edges`. Rare classes, separation and prior choices can materially affect the
Laplace approximation. A spatial association does not establish biological communication or
causation; background spatial variation can remain a confounder.

This models class-assignment uncertainty conditional on the supplied probabilities and geometry.
It does not include missed objects, segmentation or coordinate error, unmodeled correlated
classification errors, or errors from an overconfident classifier. The classifier should be
calibrated on appropriate independent data before interpreting the probabilities substantively.

## Controls and bounds

| Setting | Default | Range |
|---|---:|---|
| `label_samples_per_draw` | `min(32, floor(128 / number_of_draws))` | 1–128; total realizations at most 128 |
| `seed` | 0 | Integer 0–4294967295 |
| `intercept_prior_sd` | 2 | 0.05–5 |
| `interaction_prior_sd` | 0.5 | 0.05–5 |
| `maximum_iterations` | 100 | 5–1000 per conditional fit |

The CLI accepts `--timeout-seconds` (default 300, range 1–3600). Input is limited to 16 MiB,
2–2048 points, 2–16 types, 1–32 classifier fields and one million probability values.

Optional limits are `maximum_edges` (default 100000, at most 200000),
`maximum_memory_mib` (default 512, range 1–4096), and `maximum_work_units` (default
50000000000, at most 1000000000000). The graph is counted before allocating its edges.
Work admission includes the declared optimizer ceiling for all possible fits and the hard-label
baseline. Memory admission includes arrays, retained component covariances, graph storage and a
128 MiB runtime allowance; it is not an OS-enforced RSS limit. Existing output files are preserved.

For this command, `backend.worker_sha256` binds the entry script, `uncertain_marks.py` and
`conditional_mark.py`. It hashes their concatenated lowercase hexadecimal SHA-256 digests in
that order. Earlier results from this command recorded the digest of the entry script alone.

## Evidence

Focused tests cover coherent versus independent probability fields, the certain-label reduction,
the exact no-edge Gaussian affinity prior, mixture intervals and variance decomposition, strict
identity/probability/resource admission, and the analytic objective/gradient/Hessian against
independent calculations. A binary six-point model was also compared with 41-node-per-axis
Gaussian-Hermite posterior integration: the Laplace mean met a 0.03 absolute tolerance and variance
a 10% relative tolerance. This one approximation check is not a general coverage guarantee.

The public command was run on **64 spatially selected ORION tissue tiles** from Mini's existing
`~/marklab/runs/orion-he-aggressiveness/inputs/CRC01.npz`, with all nine stored class probabilities.
These are tile predictions, not cell-level posterior draws. Calibration and the original checkpoint
were not independently verified. The example adapter
[`prepare_uncertain_marks_orion.py`](../examples/public-cohorts/prepare_uncertain_marks_orion.py)
selects the 64 tiles nearest the coordinate-wise median without consulting probabilities, with
radius 168 µm (1.5 times tile span), seed 20261117 and the default prior scales.

Both 32- and 128-realization runs completed on the 151-edge graph. The latter had 126 distinct
label fields. The largest change in affinity mean between runs was 0.03023; the largest reported
label-sampling standard error at 128 realizations was 0.02394. For MUC–TUM, within-fit variance was
0.03064 and between-label variance 0.01539, so 33.4% of the propagated variance came from uncertain
labels. The hard counts MUC=50 and TUM=12 became expected counts 48.59 (SD 1.75) and 13.11 (SD 1.70).
These are conditional-on-score propagation results, not evidence of calibrated tissue labels or
biological interactions. Executed artifacts are in `runs/uncertain-marks-orion-2026-11-17/`.

For a new run, stream the adapter from the machine with the existing arrays and pass its JSON to
the production command. `--label-samples 32` and `--label-samples 128` reproduce the two settings.
Keep remote sources read-only and use a new output path for each run. Full cell-class probability
vectors or coherent ensemble/dropout exports are still needed to apply this workflow to cells;
the scalar CellViT confidence used in the earlier ORION embedding experiment is insufficient.
