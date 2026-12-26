//! Replicated patient LGCP whose Matern-3/2 amplitude and length scale are inferred and shared.
//!
//! The observation model, fixed effects, hierarchy priors and centring are those of
//! `replicated_arbitrary_window_lgcp_fit`, whose source request is embedded and must validate.
//! Each pattern gets an independent field `chol(K_p + jitter I) z_p`, centred within the
//! pattern, where `K_p` is Matern-3/2 over that pattern's node distances. One amplitude and one
//! length scale are shared by all patterns: `field_amplitude ~ HalfNormal(field_amplitude_scale)`
//! and `field_length_scale_um ~ HalfNormal(field_length_scale_scale_um)`; both scales and
//! `jitter` must equal the source request's fixed kernel values. The prior check covers positive
//! kernel draws and finite fields, not expected counts.

use super::posterior_validation::{fit_state_valid, summary_valid};
use super::replicated_arbitrary_window_lgcp_fit::predictive_valid;
use super::replicated_arbitrary_window_lgcp_fit::NodePosterior;
use super::replicated_arbitrary_window_lgcp_fit::PatientEffect;
use super::replicated_arbitrary_window_lgcp_fit::PatternEffect;
use super::replicated_arbitrary_window_lgcp_fit::PatternPosteriorPredictive;
use super::replicated_arbitrary_window_lgcp_fit::WorkerRequest as SourceRequest;
use crate::BackendContract;
use crate::BayesError;
use crate::FitState;
use crate::McseScalarSummary;
use crate::PosteriorDiagnostics;
use crate::SamplingSummary;
use crate::WorkerBackend;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::NullHypothesis;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Deserialize;
use serde::Serialize;

pub struct ValidationContext<'a> {
    pub source_request: &'a SourceRequest,
    pub source_request_sha256: &'a str,
    pub backend: &'a BackendContract,
    pub request_sha256: &'a str,
    pub kernel_priors: &'a KernelPriors,
    pub resources: &'a KernelResources,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KernelPriors {
    pub field_amplitude_scale: f64,
    pub field_length_scale_scale_um: f64,
    pub jitter: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KernelResources {
    pub maximum_kernel_cube_work: u64,
    pub kernel_cube_work: u64,
    pub maximum_tree_depth: u32,
    pub timeout_seconds: u64,
}

#[derive(Serialize)]
pub struct WorkerRequest<'a> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub source_backend: BackendContract,
    pub source_request_sha256: &'a str,
    pub source_request: &'a SourceRequest,
    pub kernel_priors: KernelPriors,
    pub resources: KernelResources,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Posterior {
    pub intercept: McseScalarSummary,
    pub group_effect: McseScalarSummary,
    pub covariate_effect: McseScalarSummary,
    pub patient_sd: McseScalarSummary,
    pub pattern_sd: McseScalarSummary,
    pub field_amplitude: McseScalarSummary,
    pub field_length_scale_um: McseScalarSummary,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub source_backend: WorkerBackend,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: Posterior,
    pub patient_effects: Vec<PatientEffect>,
    pub pattern_effects: Vec<PatternEffect>,
    pub nodes: Vec<NodePosterior>,
    pub pattern_posterior_predictive: Vec<PatternPosteriorPredictive>,
    pub diagnostics: PosteriorDiagnostics,
    pub kernel_cube_work: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResultDocument {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub source_backend: WorkerBackend,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: Posterior,
    pub patient_effects: Vec<PatientEffect>,
    pub pattern_effects: Vec<PatternEffect>,
    pub nodes: Vec<NodePosterior>,
    pub pattern_posterior_predictive: Vec<PatternPosteriorPredictive>,
    pub diagnostics: PosteriorDiagnostics,
    pub patient_count: usize,
    pub pattern_count: usize,
    pub total_node_count: usize,
    pub total_event_count: u64,
    pub cohort_count: usize,
    pub groups: [String; 2],
    pub kernel_priors: KernelPriors,
    pub resources: KernelResources,
    pub statistical_unit: StatisticalUnit,
    pub pattern_unit: String,
    pub null_model: NullHypothesis,
    pub assumptions: Vec<String>,
    pub finite_result_policy: String,
    pub claim_status: ClaimStatus,
}

macro_rules! fit_matches {
    ($fit:expr, $expected:expr) => {{
        let (fit, expected) = ($fit, $expected);
        let source = expected.source_request;
        let posterior = [
            &fit.posterior.intercept,
            &fit.posterior.group_effect,
            &fit.posterior.covariate_effect,
            &fit.posterior.patient_sd,
            &fit.posterior.pattern_sd,
            &fit.posterior.field_amplitude,
            &fit.posterior.field_length_scale_um,
        ];
        fit.format == "marklab.bayesian_replicated_arbitrary_window_lgcp_inferred_kernel_fit"
            && fit.version == 1
            && fit.backend.matches(expected.backend)
            && fit.source_backend.matches(&source.backend)
            && fit.input_sha256 == source.input_sha256
            && fit.request_sha256 == expected.request_sha256
            && fit.source_request_sha256 == expected.source_request_sha256
            && fit.sampling.matches(&source.sampling)
            && posterior.into_iter().all(summary_valid)
            && fit.posterior.field_amplitude.mean > 0.0
            && fit.posterior.field_length_scale_um.mean > 0.0
            && source.patient_effects_valid(&fit.patient_effects)
            && source.pattern_effects_valid(&fit.pattern_effects)
            && source.nodes_valid(&fit.nodes)
            && predictive_valid(
                &fit.pattern_posterior_predictive,
                source,
                fit.sampling.completed_draws,
            )
            && fit_state_valid(fit.fit_state, &fit.diagnostics, &source.diagnostic_policy)
    }};
}

pub fn validate_result(
    result: &WorkerResult,
    expected: &ValidationContext<'_>,
) -> Result<(), BayesError> {
    if !fit_matches!(result, expected)
        || result.kernel_cube_work != expected.resources.kernel_cube_work
    {
        return Err(BayesError::WorkerContract(
            "replicated inferred-kernel LGCP result differs".into(),
        ));
    }
    Ok(())
}

impl ResultDocument {
    pub fn validate_for(&self, expected: &ValidationContext<'_>) -> Result<(), BayesError> {
        let source = expected.source_request;
        if !fit_matches!(self, expected)
            || self.patient_count != source.patient_count()
            || self.pattern_count != source.pattern_count()
            || self.total_node_count != source.node_count()
            || self.total_event_count != source.event_count()
            || self.cohort_count != source.cohort_count()
            || self.groups != source.groups()
            || self.resources != *expected.resources
            || self.kernel_priors != *expected.kernel_priors
            || self.statistical_unit != StatisticalUnit::Patient
            || self.pattern_unit != "slide_pattern_nested_in_patient"
        {
            return Err(BayesError::WorkerContract(
                "durable inferred-kernel LGCP result identity or diagnostics differ".into(),
            ));
        }
        Ok(())
    }
}
