use crate::validation::{diagnostics_in_range, diagnostics_satisfy_policy};
use crate::{DiagnosticPolicy, FitState, McseScalarSummary, PosteriorDiagnostics};
use marklab_numerics::{all_finite, relative_eq};

pub(super) fn interval_valid([mean, sd, lower, upper]: [f64; 4]) -> bool {
    all_finite(&[mean, sd, lower, upper]) && sd >= 0.0 && lower <= upper
}

pub fn summary_valid(summary: &McseScalarSummary) -> bool {
    interval_valid([
        summary.mean,
        summary.sd,
        summary.interval_lower,
        summary.interval_upper,
    ]) && summary.mcse_mean.is_finite()
        && summary.mcse_mean >= 0.0
}

pub fn scalar_valid(summary: &McseScalarSummary, positive: bool) -> bool {
    summary_valid(summary) && (!positive || (summary.mean > 0.0 && summary.interval_lower >= 0.0))
}

pub(super) fn fit_state_valid(
    fit_state: FitState,
    diagnostics: &PosteriorDiagnostics,
    policy: &DiagnosticPolicy,
) -> bool {
    diagnostics_in_range(diagnostics)
        && (fit_state == FitState::Complete) == diagnostics_satisfy_policy(diagnostics, policy)
}

pub(super) fn replicated_counts_valid(values: [f64; 8]) -> bool {
    let [_, sd, lower, upper, tail, observed_variance, replicated_variance, variance_tail] = values;
    all_finite(&values)
        && sd >= 0.0
        && lower <= upper
        && observed_variance >= 0.0
        && replicated_variance >= 0.0
        && (0.0..=1.0).contains(&tail)
        && (0.0..=1.0).contains(&variance_tail)
}

pub(super) fn spatial_ppc_valid(
    [observed, replicated_mean, replicated_sd, tail]: [f64; 4],
) -> bool {
    all_finite(&[observed, replicated_mean, replicated_sd])
        && observed >= 0.0
        && replicated_mean >= 0.0
        && replicated_sd >= 0.0
        && (0.0..=1.0).contains(&tail)
}

pub(super) fn equal(reported: f64, declared: f64) -> bool {
    relative_eq(reported, declared, 1e-12)
}
