//! Joint patient-replicated model of point locations and conditional categorical marks.
//!
//! Each patient has two patterns: the lexicographically first trains all three fits and the
//! second is held out. Location counts on quadrature nodes follow `Poisson(weight_um2 * exp(a +
//! b g + c covariate + ecology_p))` with `g = 1` for `comparison_group`. Marks are categorical
//! given the type proportions of neighbours within `neighbor_radius_um`; `reference_type` has
//! logit 0 and the others `mark_intercept + mark_group g + mark_loading ecology_p + features
//! interaction^T`. `ecology = sd z` with `sd ~ HalfNormal(patient_ecology_scale)`; its location
//! loading is fixed at 1, fixing sign and scale. Other priors are Normal with SDs `location_sd`,
//! `group_sd`, `mark_intercept_sd`, `mark_group_sd`, `mark_loading_sd` and `interaction_sd`.
//! Baselines are location-only and mark-only fits. Held-out scores are posterior means of the
//! held-out log likelihood. `diagnostics` holds the worst case across all three fits.

use super::joint_location::{fit_state_valid, ppc_metric_valid, summary_valid};
pub use super::joint_location::{Diagnostics, PpcMetric, Sampling, Summary};
use crate::backend_versions::JAX_VERSION;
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
    pub request_sha256: &'a str,
    pub location_sha256: &'a str,
    pub mark_sha256: &'a str,
    pub sampling: &'a Sampling,
    pub resources: &'a Resources,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Priors {
    pub location_sd: f64,
    pub group_sd: f64,
    pub patient_ecology_scale: f64,
    pub mark_intercept_sd: f64,
    pub mark_group_sd: f64,
    pub mark_loading_sd: f64,
    pub interaction_sd: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    pub maximum_patients: usize,
    pub maximum_patterns: usize,
    pub maximum_types: usize,
    pub maximum_location_rows: usize,
    pub maximum_mark_points: usize,
    pub maximum_neighbor_visits: u64,
    pub neighbor_visits: u64,
    pub maximum_draw_observation_work: u64,
    pub draw_observation_work: u64,
    pub maximum_working_bytes: u64,
    pub estimated_working_bytes: u64,
    pub maximum_tree_depth: u32,
    pub timeout_seconds: u64,
    pub maximum_output_bytes: usize,
}

#[derive(Serialize)]
pub struct WorkerRequest<'a> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub location_csv: &'a str,
    pub mark_csv: &'a str,
    pub location_sha256: &'a str,
    pub mark_sha256: &'a str,
    pub reference_group: &'a str,
    pub comparison_group: &'a str,
    pub reference_type: &'a str,
    pub neighbor_radius_um: f64,
    pub priors: Priors,
    pub sampling: Sampling,
    pub resources: Resources,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointPosterior {
    pub patient_ecology_sd: Summary,
    pub mark_loadings: Vec<Summary>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PredictiveScore {
    pub mean_log_predictive_density: f64,
    pub uncertainty: Summary,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HeldoutComparison {
    pub joint: PredictiveScore,
    pub location_only: PredictiveScore,
    pub conditional_mark_only: PredictiveScore,
    pub joint_minus_separate_baselines: Summary,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PosteriorPredictive {
    pub total_count: PpcMetric,
    pub mark_proportions: PpcMetric,
    pub cross_type_enrichment: PpcMetric,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub request_sha256: String,
    pub location_sha256: String,
    pub mark_sha256: String,
    pub patient_count: usize,
    pub pattern_count: usize,
    pub training_pattern_count: usize,
    pub heldout_pattern_count: usize,
    pub type_ids: Vec<String>,
    pub training_pattern_ids: Vec<String>,
    pub heldout_pattern_ids: Vec<String>,
    pub joint_posterior: JointPosterior,
    pub heldout_comparison: HeldoutComparison,
    pub posterior_predictive: PosteriorPredictive,
    pub diagnostics: Diagnostics,
    pub fit_state: FitState,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub request_sha256: String,
    pub location_sha256: String,
    pub mark_sha256: String,
    pub patient_count: usize,
    pub pattern_count: usize,
    pub training_pattern_count: usize,
    pub heldout_pattern_count: usize,
    pub type_ids: Vec<String>,
    pub training_pattern_ids: Vec<String>,
    pub heldout_pattern_ids: Vec<String>,
    pub joint_posterior: JointPosterior,
    pub heldout_comparison: HeldoutComparison,
    pub posterior_predictive: PosteriorPredictive,
    pub diagnostics: Diagnostics,
    pub fit_state: FitState,
    pub sampling: Sampling,
    pub resources: Resources,
    pub statistical_unit: StatisticalUnit,
    pub location_likelihood: String,
    pub mark_likelihood: String,
    pub holdout_policy: String,
    pub null_model: NullHypothesis,
    pub assumptions: Vec<String>,
    pub failure_policy: String,
    pub finite_result_policy: String,
    pub claim_status: ClaimStatus,
}

macro_rules! fit_matches {
    ($fit:expr, $expected:expr) => {{
        let (fit, expected) = ($fit, $expected);
        fit.backend.matches(expected.backend)
            && fit.jax_version == JAX_VERSION
            && fit.request_sha256 == expected.request_sha256
            && fit.location_sha256 == expected.location_sha256
            && fit.mark_sha256 == expected.mark_sha256
            && fit.patient_count >= 2
            && fit.pattern_count == fit.patient_count * 2
            && fit.training_pattern_count == fit.patient_count
            && fit.heldout_pattern_count == fit.patient_count
            && fit.type_ids.len() >= 2
            && posterior_valid(&fit.joint_posterior, fit.type_ids.len())
            && comparison_valid(&fit.heldout_comparison)
            && predictive_valid(&fit.posterior_predictive)
            && fit_state_valid(fit.fit_state, &fit.diagnostics)
    }};
}

impl Output {
    pub fn validate_for(&self, expected: &ValidationContext<'_>) -> Result<(), BayesError> {
        let claim_status = if self.fit_state == FitState::Complete {
            ClaimStatus::JointSpatialAssociationNotCommunicationOrCausality
        } else {
            ClaimStatus::DiagnosticOnlyNonconvergedJointLocationMark
        };
        if self.format != "marklab.joint_replicated_location_mark_fit"
            || self.version != 1
            || !fit_matches!(self, expected)
            || self.sampling != *expected.sampling
            || self.resources != *expected.resources
            || self.statistical_unit != StatisticalUnit::Patient
            || self.claim_status != claim_status
        {
            return Err(BayesError::WorkerContract(
                "durable joint location-mark result differs".into(),
            ));
        }
        Ok(())
    }
}

pub fn validate_worker(
    result: &WorkerResult,
    expected: &ValidationContext<'_>,
) -> Result<(), BayesError> {
    if result.format != "marklab.numpyro_joint_replicated_location_mark_result"
        || result.version != 1
        || !fit_matches!(result, expected)
    {
        return Err(BayesError::WorkerContract(
            "joint location-mark backend result differs".into(),
        ));
    }
    Ok(())
}

fn posterior_valid(posterior: &JointPosterior, type_count: usize) -> bool {
    summary_valid(&posterior.patient_ecology_sd)
        && posterior.mark_loadings.len() == type_count - 1
        && posterior.mark_loadings.iter().all(summary_valid)
}

fn comparison_valid(comparison: &HeldoutComparison) -> bool {
    [
        &comparison.joint,
        &comparison.location_only,
        &comparison.conditional_mark_only,
    ]
    .into_iter()
    .all(|score| {
        score.mean_log_predictive_density == score.uncertainty.mean
            && summary_valid(&score.uncertainty)
    }) && summary_valid(&comparison.joint_minus_separate_baselines)
}

fn predictive_valid(predictive: &PosteriorPredictive) -> bool {
    [
        &predictive.total_count,
        &predictive.mark_proportions,
        &predictive.cross_type_enrichment,
    ]
    .into_iter()
    .all(ppc_metric_valid)
}

impl Priors {
    pub fn into_values(self) -> [f64; 7] {
        [
            self.location_sd,
            self.group_sd,
            self.patient_ecology_scale,
            self.mark_intercept_sd,
            self.mark_group_sd,
            self.mark_loading_sd,
            self.interaction_sd,
        ]
    }
}
