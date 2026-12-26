use super::posterior_validation::interval_valid;
use crate::{DiagnosticPolicy, FitState};
use marklab_numerics::all_finite;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    pub chains: u32,
    pub tune: u32,
    pub draws: u32,
    pub target_accept: f64,
    pub seed: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    pub mean: f64,
    pub sd: f64,
    pub interval_lower: f64,
    pub interval_upper: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PpcMetric {
    pub observed: f64,
    pub replicated_mean: f64,
    pub two_sided_tail_probability: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostics {
    pub maximum_r_hat: f64,
    pub minimum_bulk_ess: f64,
    pub minimum_tail_ess: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

pub(super) fn summary_valid(row: &Summary) -> bool {
    interval_valid([row.mean, row.sd, row.interval_lower, row.interval_upper])
}

pub(super) fn ppc_metric_valid(row: &PpcMetric) -> bool {
    all_finite(&[row.observed, row.replicated_mean])
        && (0.0..=1.0).contains(&row.two_sided_tail_probability)
}

pub(super) fn fit_state_valid(fit_state: FitState, diagnostics: &Diagnostics) -> bool {
    let policy = DiagnosticPolicy::default();
    let in_range = all_finite(&[
        diagnostics.maximum_r_hat,
        diagnostics.minimum_bulk_ess,
        diagnostics.minimum_tail_ess,
        diagnostics.minimum_ebfmi,
    ]) && diagnostics.maximum_r_hat > 0.0
        && diagnostics.minimum_bulk_ess > 0.0
        && diagnostics.minimum_tail_ess > 0.0
        && diagnostics.minimum_ebfmi >= 0.0;
    let passes = diagnostics.maximum_r_hat <= policy.maximum_r_hat
        && diagnostics.minimum_bulk_ess >= policy.minimum_bulk_ess
        && diagnostics.minimum_tail_ess >= policy.minimum_tail_ess
        && diagnostics.minimum_ebfmi >= policy.minimum_ebfmi
        && diagnostics.divergences <= policy.maximum_divergences
        && diagnostics.max_tree_depth_hits <= policy.maximum_tree_depth_hits;
    in_range && (fit_state == FitState::Complete) == passes
}
