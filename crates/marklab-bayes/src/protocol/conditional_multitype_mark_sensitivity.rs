use super::conditional_multitype_mark::Output as FitOutput;
use crate::FitState;
use crate::SensitivityStatus;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Scenario {
    pub scenario: String,
    pub intercept_prior_sd: f64,
    pub interaction_prior_sd: f64,
    pub maximum_affinity_shift_sd: f64,
    pub composite_log_score_shift_sd: f64,
    pub material: bool,
    pub result: FitOutput,
}

#[derive(Debug, Serialize)]
pub struct Output {
    pub format: &'static str,
    pub version: u32,
    pub baseline_scenario: &'static str,
    pub materiality_threshold_sd: f64,
    pub maximum_total_draw_parameter_work: u64,
    pub scenarios: Vec<Scenario>,
    pub fit_state: FitState,
    pub sensitivity_status: SensitivityStatus,
    pub statistical_unit: StatisticalUnit,
    pub assumptions: [&'static str; 4],
    pub finite_result_policy: &'static str,
    pub claim_status: ClaimStatus,
}
