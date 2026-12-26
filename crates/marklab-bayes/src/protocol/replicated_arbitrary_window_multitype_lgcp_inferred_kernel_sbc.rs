pub use super::joint_location::PpcMetric;
use std::collections::BTreeMap;

use crate::backend_versions::JAX_VERSION;
use crate::sbc::RankSummary;
use crate::sha256_hex;
use crate::BackendContract;
use crate::BayesError;
use crate::FitState;
use crate::WorkerBackend;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::NullHypothesis;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Deserialize;
use serde::Serialize;

pub struct ValidationContext<'a> {
    pub backend: &'a BackendContract,
    pub source_request_bytes: &'a [u8],
    pub request_sha256: &'a str,
    pub input_sha256: &'a str,
    pub calibration: &'a Calibration,
    pub resources: &'a Resources,
    pub posterior_draws: u32,
}

pub const SCENARIOS: [&str; 5] = [
    "positive",
    "null",
    "weak_identification",
    "boundary",
    "misspecified",
];

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub scenarios: Vec<String>,
    pub replicates_per_scenario: u32,
    pub rank_bins: u32,
    pub interval_probability: f64,
    pub latent_node_index: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    pub scenario_replicates: u64,
    pub simulated_node_type_work: u64,
    pub maximum_simulated_node_type_work: u64,
    pub total_iterations: u64,
    pub maximum_total_iterations: u64,
    pub ppc_pair_work: u64,
    pub maximum_ppc_pair_work: u64,
    pub estimated_working_bytes: u64,
    pub maximum_working_bytes: u64,
    pub maximum_output_bytes: usize,
    pub timeout_seconds: u64,
}

#[derive(Serialize)]
pub struct WorkerRequest<'a> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: &'a str,
    pub source_request: serde_json::Value,
    pub calibration: Calibration,
    pub resources: Resources,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Truth {
    pub intercept_type_a: f64,
    pub intercept_type_b: f64,
    pub group_effect_difference: f64,
    pub patient_sd_type_a: f64,
    pub pattern_sd_type_a: f64,
    pub field_amplitude: f64,
    pub field_length_scale_um: f64,
    pub latent_node_type_a: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Calibrated<T> {
    pub intercept_type_a: T,
    pub group_effect_difference: T,
    pub patient_sd_type_a: T,
    pub pattern_sd_type_a: T,
    pub field_amplitude: T,
    pub field_length_scale_um: T,
    pub latent_node_type_a: T,
}

impl<T: Copy> Calibrated<T> {
    /// In the order of `PARAMETERS`.
    fn values(&self) -> [T; 7] {
        [
            self.field_amplitude,
            self.field_length_scale_um,
            self.group_effect_difference,
            self.intercept_type_a,
            self.latent_node_type_a,
            self.patient_sd_type_a,
            self.pattern_sd_type_a,
        ]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PosteriorPredictive {
    pub counts: PpcMetric,
    pub cross_type_enrichment: PpcMetric,
    pub mark_proportions: PpcMetric,
    pub clustering: PpcMetric,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDisposition {
    pub scenario: String,
    pub replicate: u32,
    pub status: ScenarioStatus,
    pub failure_reason: Option<String>,
    pub simulated_total_events: u64,
    pub truth: Truth,
    pub ranks: Option<Calibrated<u32>>,
    pub coverage_90: Option<Calibrated<bool>>,
    pub posterior_predictive: Option<PosteriorPredictive>,
    pub r_hat: Option<f64>,
    pub ess_bulk: Option<f64>,
    pub ess_tail: Option<f64>,
    pub minimum_ebfmi: Option<f64>,
    pub divergences: Option<u64>,
    pub max_tree_depth_hits: Option<u64>,
}

marklab_core::vocabulary_enum! {
    pub enum ScenarioStatus {
        Complete => "complete",
        Failed => "failed",
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterDiagnostics {
    pub completed_replicates: u64,
    pub rank_histogram: Vec<u32>,
    pub coverage_90: f64,
    pub mean_normalized_rank: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub scenario_dispositions: Vec<ScenarioDisposition>,
    pub rank_diagnostics: BTreeMap<String, ParameterDiagnostics>,
    pub pattern_representation: String,
    pub cross_type_dependence_estimand: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub calibration: Calibration,
    pub resources: Resources,
    pub scenario_dispositions: Vec<ScenarioDisposition>,
    pub rank_diagnostics: BTreeMap<String, ParameterDiagnostics>,
    pub pattern_representation: String,
    pub cross_type_dependence_estimand: String,
    pub statistical_unit: StatisticalUnit,
    pub null_model: NullHypothesis,
    pub assumptions: Vec<String>,
    pub failure_policy: String,
    pub finite_result_policy: String,
    pub claim_status: ClaimStatus,
}

/// The keys of `rank_diagnostics`, in order.
const PARAMETERS: [&str; 7] = [
    "field_amplitude",
    "field_length_scale_um",
    "group_effect_difference",
    "intercept_type_a",
    "latent_node_type_a",
    "patient_sd_type_a",
    "pattern_sd_type_a",
];

macro_rules! outcome_matches {
    ($outcome:expr, $expected:expr) => {{
        let (outcome, expected) = ($outcome, $expected);
        outcome.backend.matches(expected.backend)
            && outcome.jax_version == JAX_VERSION
            && outcome.input_sha256 == expected.input_sha256
            && outcome.request_sha256 == expected.request_sha256
            && outcome.source_request_sha256 == sha256_hex(expected.source_request_bytes)
            && outcome.pattern_representation
                == "complete_quadrature_resolved_counting_measure_on_exact_window"
            && outcome.cross_type_dependence_estimand
                == "not_estimated_current_model_uses_conditionally_independent_type_fields"
            && outcome_valid(
                &outcome.scenario_dispositions,
                &outcome.rank_diagnostics,
                outcome.fit_state,
                expected,
            )
    }};
}

impl Output {
    pub fn validate_for(&self, expected: &ValidationContext<'_>) -> Result<(), BayesError> {
        if self.format != "marklab.replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc"
            || self.version != 1
            || !outcome_matches!(self, expected)
            || self.calibration != *expected.calibration
            || self.resources != *expected.resources
            || self.statistical_unit != StatisticalUnit::Patient
            || self.claim_status != ClaimStatus::ExperimentalMultitypeSbcDiagnostic
        {
            return Err(BayesError::WorkerContract(
                "durable multitype SBC result differs".into(),
            ));
        }
        Ok(())
    }
}

pub fn validate_worker(
    result: &WorkerResult,
    expected: &ValidationContext<'_>,
) -> Result<(), BayesError> {
    if result.format
        != "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc_result"
        || result.version != 1
        || !outcome_matches!(result, expected)
    {
        return Err(BayesError::WorkerContract(
            "multitype SBC backend result differs".into(),
        ));
    }
    Ok(())
}

fn outcome_valid(
    dispositions: &[ScenarioDisposition],
    rank_diagnostics: &BTreeMap<String, ParameterDiagnostics>,
    fit_state: FitState,
    expected: &ValidationContext<'_>,
) -> bool {
    let per_scenario = expected.calibration.replicates_per_scenario as usize;
    let dispositions_valid = dispositions.len() == expected.resources.scenario_replicates as usize
        && dispositions.iter().enumerate().all(|(index, row)| {
            row.scenario == SCENARIOS[index / per_scenario]
                && row.replicate == (index % per_scenario) as u32
                && match row.status {
                    ScenarioStatus::Complete => {
                        row.failure_reason.is_none()
                            && row.ranks.is_some()
                            && row.coverage_90.is_some()
                            && row.posterior_predictive.is_some()
                    }
                    ScenarioStatus::Failed => row
                        .failure_reason
                        .as_ref()
                        .is_some_and(|value| !value.is_empty()),
                }
        });
    let completed = dispositions
        .iter()
        .filter(|row| row.status == ScenarioStatus::Complete)
        .filter_map(|row| {
            Some((
                row.ranks.as_ref()?.values(),
                row.coverage_90.as_ref()?.values(),
            ))
        })
        .collect::<Vec<_>>();
    let summary_valid = |(index, row): (usize, &ParameterDiagnostics)| {
        let ranks = completed
            .iter()
            .map(|(ranks, covered)| (ranks[index], covered[index]));
        row.completed_replicates == completed.len() as u64
            && RankSummary::new(
                ranks,
                expected.posterior_draws,
                expected.calibration.rank_bins,
            )
            .is_some_and(|expected| {
                row.rank_histogram == expected.histogram
                    && expected.matches(row.coverage_90, row.mean_normalized_rank)
            })
    };
    dispositions_valid
        && (fit_state == FitState::Complete) == (completed.len() == dispositions.len())
        && rank_diagnostics.keys().eq(PARAMETERS)
        && rank_diagnostics.values().enumerate().all(summary_valid)
}

pub fn assumptions() -> [&'static str; 5] {
    [
        "simulation_and_refit_use_the_same_declared_quadrature_likelihood",
        "positive_null_weak_boundary_and_misspecified_scenarios_are_fixed_before_fitting",
        "type_fields_are_conditionally_independent_given_the_shared_kernel_scales",
        "cross_type_enrichment_is_a_posterior_predictive_summary_not_a_dependence_parameter",
        "patients_not_patterns_nodes_types_or_events_are_population_replicates",
    ]
}
