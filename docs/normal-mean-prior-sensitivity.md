# Normal-mean prior sensitivity

`marklab bayes normal-mean-prior-sensitivity` answers one question: would your conclusion
change under a different reasonable prior? For independent Normal measurements with known
SD, it computes the exact posterior under each candidate Normal prior for the mean and
reports whether a decision such as "the mean exceeds 1 with at least 95% probability"
holds. Research tier; runs in Rust, no Python.

```sh
marklab bayes normal-mean-prior-sensitivity \
  --input observations.csv --priors priors.csv --base-prior base \
  --known-sigma 1 --decision-threshold 1 \
  --decision-probability-threshold 0.95 --material-mean-shift 0.5 \
  --timeout-seconds 60 --out sensitivity.json
```

- `observations.csv`: header `observation`, then one number per row.
- `priors.csv`: header `prior_name,prior_mean,prior_sd`, then 2 to 32 uniquely named priors,
  for example `base,0,1`, `skeptical,-2,0.5` and `wide,0,10`.

## Calculation

With `n` measurements `y`, known SD `sigma` and prior `Normal(m0, s0²)`, the posterior has
variance `v = 1 / (1/s0² + n/sigma²)` and mean `m = v * (m0/s0² + sum(y)/sigma²)`. The decision
holds when `P(mean > --decision-threshold)` is at least `--decision-probability-threshold`.

## Output

One entry per prior, sorted by name; differences are alternative minus base. The document
is `marklab.bayesian_normal_mean_prior_sensitivity` version 2 with `backend: "native_rust"`.

| Field | Meaning |
|---|---|
| `loo_elpd` | Sum of leave-one-out log predictive densities; higher is better |
| `conclusion_changed` | This prior reaches a different decision than the base prior |
| `material_mean_shift` | The posterior mean moved by at least `--material-mean-shift` |
| `decision_stable` | No listed prior changed the decision |

For observations 1, 2, 3, 4 the base posterior mean is 2 (SD 0.447) and `P(mu > 1)` is
0.987. The skeptical prior changes the decision and moves the mean by -1.75.

## Limits

- Stability covers only the priors you list, not other priors or model assumptions.
- `loo_elpd` has no uncertainty, and the result does not pick a winner.
