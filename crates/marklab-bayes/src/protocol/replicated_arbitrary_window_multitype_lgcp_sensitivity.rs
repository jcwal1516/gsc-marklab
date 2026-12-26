use super::replicated_arbitrary_window_multitype_lgcp::Output as FitOutput;
use super::replicated_arbitrary_window_multitype_lgcp_agreement::NumpyroView;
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
    pub field_amplitude: f64,
    pub field_length_scale_um: f64,
    pub maximum_type_group_shift_sd: f64,
    pub maximum_pairwise_group_difference_shift_sd: f64,
    pub maximum_patient_effect_shift_sd: f64,
    pub maximum_pattern_effect_shift_sd: f64,
    pub maximum_hierarchy_scale_shift_sd: f64,
    pub maximum_expected_count_shift_sd: f64,
    pub material_sensitivity: bool,
    pub fit: serde_json::Value,
}

#[derive(Debug, Serialize)]
pub struct Resources {
    pub scenario_count: usize,
    pub maximum_processes: usize,
    pub per_scenario_draw_node_type_work: u64,
    pub total_draw_node_type_work: u64,
    pub maximum_total_draw_node_type_work: u64,
    pub timeout_seconds_per_process: u64,
}

#[derive(Debug, Serialize)]
pub struct Output {
    pub format: &'static str,
    pub version: u32,
    pub baseline_request_sha256: String,
    pub scenarios: Vec<ScenarioOutput>,
    pub materiality_standard_deviations: f64,
    pub material_sensitivity: bool,
    pub fit_state: FitState,
    pub resources: Resources,
    pub statistical_unit: StatisticalUnit,
    pub assumptions: [&'static str; 5],
    pub finite_result_policy: &'static str,
    pub claim_status: ClaimStatus,
}

/// Largest shifts in the order of the [`ScenarioOutput`] fields.
pub fn standardized_shifts(baseline: &FitOutput, scenario: &NumpyroView) -> [f64; 6] {
    let types = |quantity| {
        let (before, after) = (&baseline.type_posteriors, &scenario.type_posteriors);
        maximum_shift(before, after, MINIMUM_SD, quantity)
    };
    [
        types(|row| &row.group_effect),
        maximum_shift(
            &baseline.group_effect_differences,
            &scenario.group_effect_differences,
            MINIMUM_SD,
            |row| &row.difference,
        ),
        maximum_shift(
            &baseline.patient_type_effects,
            &scenario.patient_type_effects,
            MINIMUM_SD,
            |row| &row.effect,
        ),
        maximum_shift(
            &baseline.pattern_type_effects,
            &scenario.pattern_type_effects,
            MINIMUM_SD,
            |row| &row.effect,
        ),
        types(|row| &row.patient_sd).max(types(|row| &row.pattern_sd)),
        maximum_shift(
            &baseline.node_type_posteriors,
            &scenario.node_type_posteriors,
            MINIMUM_SD,
            |row| &row.expected_count,
        ),
    ]
}
