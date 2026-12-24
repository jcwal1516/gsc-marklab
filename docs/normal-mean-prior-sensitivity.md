# Normal-mean prior sensitivity

```sh
marklab bayes normal-mean-prior-sensitivity \
  --input observations.csv --priors priors.csv --base-prior base \
  --known-sigma 1 --decision-threshold 1 \
  --decision-probability-threshold 0.95 --material-mean-shift 0.5 \
  --timeout-seconds 60 --out sensitivity.json
```

CSV `observation`, one value/row. `prior_name,prior_mean,prior_sd` for 2–32 unique
priors, e.g. `base,0,1`, `skeptical,-2,0.5` and `wide,0,10`.

Independent Normal observations, known SD σ and Normal(m₀,s₀²) prior give
`v=1/(1/s₀²+n/σ²)`, `m=v(m₀/s₀²+Σy/σ²)`.
The decision holds when `P(μ > --decision-threshold) ≥ --decision-probability-threshold`.

`marklab.bayesian_normal_mean_prior_sensitivity` v2 (`native_rust`) sorts by name.
Differences are alternative minus base. `conclusion_changed` and `material_mean_shift`
check decision and absolute shift threshold. `decision_stable` covers listed priors only.
Higher summed leave-one-out log predictive density (`loo_elpd`) is better.
No uncertainty estimate or automatic selection.

For 1,2,3,4 the base gives m=2, SD=0.447 and P(μ>1)=0.987.
The skeptical prior shifts m by −1.75 and reverses the decision.
