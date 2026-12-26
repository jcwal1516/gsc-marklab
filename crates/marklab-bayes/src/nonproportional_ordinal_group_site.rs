use crate::is_worker_timeout;
use crate::validation::require_identifier;

use serde::{Deserialize, Serialize};

use crate::ClaimStatus;
use crate::{
    model::{pymc_contract, WORKER_REQUEST_FORMAT, WORKER_REQUEST_VERSION},
    ordinal_group::{
        OrdinalChecks, OrdinalCutpointPosterior, OrdinalLevelPosterior, OrdinalLevelPredictive,
    },
    ordinal_group_site_hierarchy::{validate_site_design, OrdinalGroupSitePatientData},
    validation::{claim_if_complete, is_sha256, validate_fit_state, SummarySupport},
    BackendContract, BayesError, DiagnosticPolicy, FitState, NutsSamplingSpec,
    PosteriorDiagnostics, SamplingSummary, ScalarSummary, WorkerBackend,
};
use marklab_core::backend::BackendCapability;
use marklab_core::backend::ModelMaturity;

/// Ordinal outcomes with group-specific cutpoints and shared site intercepts.
///
/// The categorical likelihood uses `P(y_i <= k) = sigmoid(c_group,k - a_site)`.
/// Each group has a separate ordered cutpoint vector with normal prior densities
/// centered at `K - 1` evenly spaced values from -1.5 to 1.5 and SD
/// `cutpoint_prior_sd`. The threshold-specific group effect is the reference
/// cutpoint minus the comparison cutpoint. Site intercepts are non-centered:
/// `a = sigma * (z - mean(z))`, `z_s ~ Normal(0, 1)`, and
/// `sigma ~ HalfNormal(site_intercept_sd_prior_sd)` with the argument specifying
/// the underlying normal SD. Intercepts sum to zero; reported group probabilities
/// weight sites equally.
#[derive(Clone, Debug)]
pub struct NonproportionalOrdinalGroupSiteSpec {
    pub reference_group: String,
    pub comparison_group: String,
    pub ordered_levels: Vec<String>,
    pub cutpoint_prior_sd: f64,
    pub site_intercept_sd_prior_sd: f64,
    pub patients: Vec<OrdinalGroupSitePatientData>,
}

#[derive(Clone, Debug, Serialize)]
pub struct NonproportionalOrdinalGroupSiteModelIr {
    pub format: &'static str,
    pub version: u32,
    pub family: &'static str,
    pub reference_group: String,
    pub comparison_group: String,
    pub ordered_levels: Vec<String>,
    pub group_cutpoint_prior: &'static str,
    pub cutpoint_prior_sd: f64,
    pub site_intercept_prior: &'static str,
    pub site_intercept_sd_prior_sd: f64,
    pub threshold_effect_definition: &'static str,
    pub probability_constraint: &'static str,
    pub group_probability_standardization: &'static str,
    pub likelihood: &'static str,
    pub observation_unit: &'static str,
    pub biological_unit: &'static str,
    pub backend_capability: BackendCapability,
    pub maturity: ModelMaturity,
}

#[derive(Clone, Debug, Serialize)]
pub struct NonproportionalOrdinalGroupSiteResources {
    pub maximum_patients: u32,
    pub maximum_sites: u32,
    pub maximum_levels: u32,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct NonproportionalOrdinalGroupSiteWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub model: NonproportionalOrdinalGroupSiteModelIr,
    pub site_ids: Vec<String>,
    pub patients: Vec<OrdinalGroupSitePatientData>,
    pub sampling: NutsSamplingSpec,
    pub resources: NonproportionalOrdinalGroupSiteResources,
    pub diagnostic_policy: DiagnosticPolicy,
}

impl NonproportionalOrdinalGroupSiteWorkerRequest {
    pub fn new(
        spec: NonproportionalOrdinalGroupSiteSpec,
        sampling: NutsSamplingSpec,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        sampling.validate()?;
        require_identifier(
            "nonproportional ordinal reference_group",
            &spec.reference_group,
        )?;
        require_identifier(
            "nonproportional ordinal comparison_group",
            &spec.comparison_group,
        )?;
        if spec.reference_group == spec.comparison_group
            || !(2..=8).contains(&spec.ordered_levels.len())
            || !spec.cutpoint_prior_sd.is_finite()
            || spec.cutpoint_prior_sd <= 0.0
            || !spec.site_intercept_sd_prior_sd.is_finite()
            || spec.site_intercept_sd_prior_sd <= 0.0
            || !(32..=1_024).contains(&spec.patients.len())
            || !is_sha256(&environment_lock_sha256)
            || !is_sha256(&worker_sha256)
            || !is_worker_timeout(timeout_seconds)
        {
            return Err(BayesError::InvalidSpec(
                "nonproportional ordinal controls or identities are invalid".into(),
            ));
        }
        let (patients, site_ids) = validate_site_design(
            "nonproportional ordinal",
            "nonproportional ordinal requires 8-64 sites, both groups per site, and every level",
            [&spec.reference_group, &spec.comparison_group],
            &spec.ordered_levels,
            spec.patients,
        )?;
        let maximum_total_iterations = 400_000;
        if sampling.total_iterations() > maximum_total_iterations {
            return Err(BayesError::InvalidSpec(
                "nonproportional ordinal iteration limit exceeded".into(),
            ));
        }
        Ok(Self {
            format: WORKER_REQUEST_FORMAT,
            version: WORKER_REQUEST_VERSION,
            backend: pymc_contract(environment_lock_sha256, worker_sha256),
            model: NonproportionalOrdinalGroupSiteModelIr {
                format: "marklab.bayesian_model_ir",
                version: 1,
                family: "patient_nonproportional_ordinal_group_site",
                reference_group: spec.reference_group,
                comparison_group: spec.comparison_group,
                ordered_levels: spec.ordered_levels,
                group_cutpoint_prior: "two_independent_ordered_normal_vectors",
                cutpoint_prior_sd: spec.cutpoint_prior_sd,
                site_intercept_prior: "sum_zero_noncentered_normal",
                site_intercept_sd_prior_sd: spec.site_intercept_sd_prior_sd,
                threshold_effect_definition: "reference_cutpoint_minus_comparison_cutpoint",
                probability_constraint: "each_group_cutpoint_vector_strictly_ordered",
                group_probability_standardization: "equal_weight_sites",
                likelihood: "ordered_logistic_patient_outcome",
                observation_unit: "one_complete_ordered_outcome_per_patient",
                biological_unit: "patient",
                backend_capability: BackendCapability::Nuts,
                maturity: ModelMaturity::Experimental,
            },
            site_ids,
            patients,
            sampling,
            resources: NonproportionalOrdinalGroupSiteResources {
                maximum_patients: 1_024,
                maximum_sites: 64,
                maximum_levels: 8,
                maximum_total_iterations,
                maximum_output_bytes: 2 * 1_048_576,
                timeout_seconds,
            },
            diagnostic_policy: DiagnosticPolicy::default(),
        })
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalThresholdGroupEffect {
    pub threshold_after_level: String,
    pub summary: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NonproportionalOrdinalSitePosterior {
    pub site_id: String,
    pub intercept: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NonproportionalOrdinalGroupSitePosterior {
    pub reference_cutpoints: Vec<OrdinalCutpointPosterior>,
    pub comparison_cutpoints: Vec<OrdinalCutpointPosterior>,
    pub threshold_group_log_odds_effects: Vec<OrdinalThresholdGroupEffect>,
    pub site_intercept_sd: ScalarSummary,
    pub sites: Vec<NonproportionalOrdinalSitePosterior>,
    pub levels: Vec<OrdinalLevelPosterior>,
    pub reference_expected_code: ScalarSummary,
    pub comparison_expected_code: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NonproportionalOrdinalGroupSitePosteriorPredictive {
    pub levels: Vec<OrdinalLevelPredictive>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NonproportionalOrdinalGroupSiteWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: NonproportionalOrdinalGroupSitePosterior,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: NonproportionalOrdinalGroupSitePosteriorPredictive,
}

const CHECKS: OrdinalChecks = OrdinalChecks {
    summary_error: "nonproportional ordinal posterior summary invalid",
    cutpoint_error: "nonproportional cutpoint order mismatch",
    level_error: "level order mismatch",
    observed_error: "observed PPC mismatch",
    predictive_error: "nonproportional ordinal predictive summary is invalid",
    total_error: "probabilities do not sum to one",
};

impl NonproportionalOrdinalGroupSiteWorkerResult {
    pub fn validate(
        &self,
        request: &NonproportionalOrdinalGroupSiteWorkerRequest,
        sha: &str,
    ) -> Result<(), BayesError> {
        let levels = &request.model.ordered_levels;
        let thresholds = levels.len() - 1;
        if self.format != "marklab.pymc_nonproportional_ordinal_group_site_worker_result"
            || self.version != 1
            || !self.backend.matches(&request.backend)
            || self.request_sha256 != sha
            || self.posterior.reference_cutpoints.len() != thresholds
            || self.posterior.comparison_cutpoints.len() != thresholds
            || self.posterior.threshold_group_log_odds_effects.len() != thresholds
            || self.posterior.sites.len() != request.site_ids.len()
            || self.posterior.levels.len() != levels.len()
            || self.posterior_predictive.levels.len() != levels.len()
        {
            return Err(BayesError::WorkerContract(
                "nonproportional ordinal identity or dimensions mismatch".into(),
            ));
        }
        if !self.sampling.matches(&request.sampling) {
            return Err(BayesError::WorkerContract(
                "nonproportional ordinal sampling mismatch".into(),
            ));
        }
        for index in 0..thresholds {
            CHECKS.cutpoint(levels, &self.posterior.reference_cutpoints, index)?;
            CHECKS.cutpoint(levels, &self.posterior.comparison_cutpoints, index)?;
            let effect = &self.posterior.threshold_group_log_odds_effects[index];
            if effect.threshold_after_level != levels[index] {
                return Err(BayesError::WorkerContract(
                    "threshold effect order mismatch".into(),
                ));
            }
            CHECKS.summary(&effect.summary, SummarySupport::Real)?;
        }
        CHECKS.summary(&self.posterior.site_intercept_sd, SummarySupport::Positive)?;
        for (site, id) in self.posterior.sites.iter().zip(&request.site_ids) {
            if site.site_id != *id {
                return Err(BayesError::WorkerContract("site order mismatch".into()));
            }
            CHECKS.summary(&site.intercept, SummarySupport::Real)?;
        }
        CHECKS.levels(
            levels,
            [
                &request.model.reference_group,
                &request.model.comparison_group,
            ],
            request
                .patients
                .iter()
                .map(|patient| (patient.group.as_str(), patient.outcome_code)),
            &self.posterior.levels,
            &self.posterior_predictive.levels,
        )?;
        CHECKS.expected_codes(
            levels,
            &self.posterior.reference_expected_code,
            &self.posterior.comparison_expected_code,
        )?;
        validate_fit_state(
            self.fit_state,
            &self.diagnostics,
            &request.diagnostic_policy,
            "fit state disagrees with diagnostics",
        )
    }
    pub fn into_result(
        self,
        request: NonproportionalOrdinalGroupSiteWorkerRequest,
        input: NonproportionalOrdinalGroupSiteInputIdentity,
    ) -> NonproportionalOrdinalGroupSiteResult {
        NonproportionalOrdinalGroupSiteResult {
            format: "marklab.bayesian_nonproportional_ordinal_group_site",
            version: 1,
            backend: self.backend,
            model: request.model,
            input,
            sampling: self.sampling,
            fit_state: self.fit_state,
            posterior: self.posterior,
            diagnostics: self.diagnostics,
            posterior_predictive: self.posterior_predictive,
            seed: request.sampling.seed,
            claim_status: claim_if_complete(
                self.fit_state,
                ClaimStatus::ExperimentalPatientNonproportionalOrdinalGroupAssociation,
            ),
            request_sha256: self.request_sha256,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct NonproportionalOrdinalGroupSiteInputIdentity {
    pub path: String,
    pub patient_data_sha256: String,
    pub patient_count: usize,
    pub site_count: usize,
    pub level_count: usize,
    pub reference_patients: usize,
    pub comparison_patients: usize,
}
#[derive(Debug, Serialize)]
pub struct NonproportionalOrdinalGroupSiteResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub model: NonproportionalOrdinalGroupSiteModelIr,
    pub input: NonproportionalOrdinalGroupSiteInputIdentity,
    pub sampling: SamplingSummary,
    pub fit_state: FitState,
    pub posterior: NonproportionalOrdinalGroupSitePosterior,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: NonproportionalOrdinalGroupSitePosteriorPredictive,
    pub seed: u64,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_group_confounded_site() {
        let mut patients = Vec::new();
        for site in 0..8 {
            for patient in 0..4 {
                for group in ["MSS", if site == 7 { "MSS" } else { "MSI" }] {
                    patients.push(OrdinalGroupSitePatientData {
                        patient_id: format!("s{site}-{group}-{patient}"),
                        site_id: format!("s{site}"),
                        group: group.into(),
                        outcome_code: if group == "MSS" {
                            (patient % 2) as u32
                        } else {
                            2 + (patient % 2) as u32
                        },
                    });
                }
            }
        }
        assert!(NonproportionalOrdinalGroupSiteWorkerRequest::new(
            NonproportionalOrdinalGroupSiteSpec {
                reference_group: "MSS".into(),
                comparison_group: "MSI".into(),
                ordered_levels: vec!["I".into(), "II".into(), "III".into(), "IV".into()],
                cutpoint_prior_sd: 2.0,
                site_intercept_sd_prior_sd: 1.0,
                patients,
            },
            NutsSamplingSpec {
                chains: 2,
                tune_per_chain: 100,
                draws_per_chain: 100,
                target_accept: 0.9,
                seed: 1,
            },
            "0".repeat(64),
            "1".repeat(64),
            60,
        )
        .is_err());
    }
}
