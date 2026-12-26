use super::replicated_arbitrary_window_lgcp_fit::ResultDocument;
use super::scenario_shift::{mean_shift, rms_shift, GridSummary};
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Scenario {
    pub name: String,
    pub patient_sd_prior_scale: f64,
    pub pattern_sd_prior_scale: f64,
    pub field_amplitude: f64,
    pub field_length_scale_um: f64,
    pub fit: ResultDocument,
    pub intercept_standardized_shift: f64,
    pub group_effect_standardized_shift: f64,
    pub covariate_effect_standardized_shift: f64,
    pub patient_sd_standardized_shift: f64,
    pub pattern_sd_standardized_shift: f64,
    pub patient_effect_rms_standardized_shift: f64,
    pub pattern_effect_rms_standardized_shift: f64,
    pub maximum_standardized_shift: f64,
    pub material_change: bool,
}

#[derive(Debug, Serialize)]
pub struct SensitivityResult {
    pub format: &'static str,
    pub version: u32,
    pub scenarios: Vec<Scenario>,
    #[serde(flatten)]
    pub summary: GridSummary,
    pub total_draw_node_work: u64,
    pub statistical_unit: StatisticalUnit,
    pub assumptions: [&'static str; 3],
    pub finite_result_policy: &'static str,
    pub claim_status: ClaimStatus,
}

/// Shifts in the order of the [`Scenario`] fields.
pub fn standardized_shifts(baseline: &ResultDocument, fit: &ResultDocument) -> [f64; 7] {
    let (before, after) = (&baseline.posterior, &fit.posterior);
    let shift = |before, after| mean_shift(before, after, f64::EPSILON);
    [
        shift(&before.intercept, &after.intercept),
        shift(&before.group_effect, &after.group_effect),
        shift(&before.covariate_effect, &after.covariate_effect),
        shift(&before.patient_sd, &after.patient_sd),
        shift(&before.pattern_sd, &after.pattern_sd),
        rms_shift(
            &baseline.patient_effects,
            &fit.patient_effects,
            |row| &row.effect,
            |effect| effect.sd,
        ),
        rms_shift(
            &baseline.pattern_effects,
            &fit.pattern_effects,
            |row| &row.effect,
            |effect| effect.sd,
        ),
    ]
}
