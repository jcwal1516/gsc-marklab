use super::replicated_conditional_multitype_mark::Output as FitOutput;
use super::replicated_conditional_multitype_mark_agreement::NumpyroResult;
use super::scenario_shift::maximum_shift;
use crate::FitState;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Serialize;

const MINIMUM_SD: f64 = f64::MIN_POSITIVE;

#[derive(Debug, Serialize)]
pub struct ScenarioOutput {
    pub scenario: String,
    pub patient_sd_prior_scale: f64,
    pub pattern_sd_prior_scale: f64,
    pub maximum_group_affinity_shift_sd: f64,
    pub maximum_patient_affinity_shift_sd: f64,
    pub maximum_hierarchy_scale_shift_sd: f64,
    pub material_prior_sensitivity: bool,
    pub fit: serde_json::Value,
}

#[derive(Debug, Serialize)]
pub struct Resources {
    pub scenario_count: usize,
    pub maximum_processes: usize,
    pub per_scenario_draw_parameter_work: u64,
    pub total_draw_parameter_work: u64,
    pub maximum_total_draw_parameter_work: u64,
    pub timeout_seconds_per_process: u64,
}

#[derive(Debug, Serialize)]
pub struct Output {
    pub format: &'static str,
    pub version: u32,
    pub baseline_request_sha256: String,
    pub scenarios: Vec<ScenarioOutput>,
    pub materiality_standard_deviations: f64,
    pub material_prior_sensitivity: bool,
    pub fit_state: FitState,
    pub resources: Resources,
    pub statistical_unit: StatisticalUnit,
    pub assumptions: [&'static str; 5],
    pub finite_result_policy: &'static str,
    pub claim_status: ClaimStatus,
}

/// Largest shifts in the order of the [`ScenarioOutput`] fields.
pub fn standardized_shifts(baseline: &FitOutput, scenario: &NumpyroResult) -> [f64; 3] {
    [
        maximum_shift(
            &baseline.group_affinity_shifts,
            &scenario.group_affinity_shifts,
            MINIMUM_SD,
            |row| &row.contrast,
        ),
        maximum_shift(
            &baseline.patient_affinities,
            &scenario.patient_affinities,
            MINIMUM_SD,
            |row| &row.contrast,
        ),
        maximum_shift(
            &baseline.hierarchy_scales,
            &scenario.hierarchy_scales,
            MINIMUM_SD,
            |row| &row.scale,
        ),
    ]
}
