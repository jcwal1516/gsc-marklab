use super::conditional_multitype_mark_sbc::{pair_names, Design, Model, ReportText};
use super::replicated_conditional_multitype_mark::WorkerRequest as FitRequest;
use crate::sbc::NumpyroSbc;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Serialize;

pub const REPLICATED: Model = Model {
    names: NumpyroSbc {
        label: "replicated conditional-mark",
        request_format: "marklab.numpyro_replicated_conditional_multitype_mark_sbc_request",
        result_format: "marklab.numpyro_replicated_conditional_multitype_mark_sbc_result",
    },
    report_format: "marklab.replicated_conditional_multitype_mark_sbc",
    text: ReportText {
        statistical_unit: StatisticalUnit::Patient,
        generative_model: "exact_normalized_finite_state_patient_pattern_hierarchical_gibbs",
        fitted_model: "patient_pattern_hierarchical_single_site_composite_pseudoposterior",
        assumptions: &[
            "patient_and_pattern_hierarchy_truths_are_drawn_from_the_declared_fit_priors",
            "every_pattern_state_is_enumerated_exactly_conditional_on_its_hierarchy_truth",
            "patients_are_the_population_replicates_and_patterns_remain_nested",
            "every_failed_replicate_is_retained_with_its_exact_reason",
            "calibration_failure_is_not_repaired_by_threshold_or_seed_search",
        ],
        finite_result_policy:
            "accept_only_complete_dispositions_finite_diagnostics_and_declared_rank_coverage_bounds",
        claim_status: ClaimStatus::ExperimentalSimulationCalibration,
    },
};

impl Design {
    /// Every pattern of `fit` must have as many points as the first.
    pub fn replicated(fit: &FitRequest) -> Self {
        let scales = [
            "patient_intercept_sd",
            "patient_potential_sd",
            "pattern_intercept_sd",
            "pattern_potential_sd",
        ];
        Self {
            model: &REPLICATED,
            input_sha256: fit.input_sha256.clone(),
            types: fit.type_ids.len(),
            patterns: Some(fit.patterns.len()),
            points_per_pattern: fit.patterns[0].point_count,
            parameters: pair_names("baseline_affinity", &fit.type_ids)
                .chain(pair_names("group_affinity_shift", &fit.type_ids))
                .chain(scales.map(str::to_owned))
                .collect(),
            sampling: fit.sampling.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Resources {
    pub maximum_states_per_pattern: u64,
    pub states_per_pattern: u64,
    pub points_per_pattern: usize,
    pub pattern_count: usize,
    pub maximum_enumeration_work: u64,
    pub enumeration_work: u64,
    pub maximum_enumeration_bytes: u64,
    pub enumeration_bytes: u64,
    pub maximum_total_iterations: u64,
    pub total_iterations: u64,
    pub maximum_output_bytes: usize,
    pub timeout_seconds: u64,
}
