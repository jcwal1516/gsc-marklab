use crate::is_worker_timeout;
use crate::validation::require_identifier;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ClaimStatus;
use crate::{
    model::{PYMC_VERSION, WORKER_REQUEST_FORMAT, WORKER_REQUEST_VERSION},
    ordinal_group::{
        OrdinalChecks, OrdinalCutpointPosterior, OrdinalLevelPosterior, OrdinalLevelPredictive,
    },
    validation::{diagnostics_satisfy_policy, is_sha256, SummarySupport},
    BackendContract, BayesError, DiagnosticPolicy, FitState, NutsSamplingSpec,
    PosteriorDiagnostics, SamplingSummary, ScalarSummary, WorkerBackend,
};
use marklab_core::backend::BackendCapability;
use marklab_core::backend::ModelMaturity;

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupSitePatientData {
    pub patient_id: String,
    pub site_id: String,
    pub group: String,
    pub outcome_code: u32,
}

/// Proportional-odds outcomes with site intercepts and site-varying group effects.
///
/// For patient `i` at site `s`, the likelihood satisfies
/// `P(y_i <= k) = sigmoid(c_k - eta_i)`, with
/// `eta_i = a_s + g_i * (beta + b_s)` and comparison indicator `g_i`.
/// Cutpoints have ordered normal prior densities centered at `K - 1` evenly
/// spaced values from -1.5 to 1.5 with SD `cutpoint_prior_sd`;
/// `beta ~ Normal(0, group_effect_prior_sd)`. Non-centered site effects are
/// `a = sigma_a * (z_a - mean(z_a))` and `b = sigma_b * (z_b - mean(z_b))`,
/// using independent standard-normal raw effects and half-normal priors on
/// `sigma_a` and `sigma_b` with underlying normal SDs
/// `site_intercept_sd_prior_sd` and `site_group_slope_sd_prior_sd`.
/// Both site-effect vectors sum to zero; reported group probabilities weight
/// sites equally.
#[derive(Clone, Debug)]
pub struct OrdinalGroupSiteHierarchySpec {
    pub reference_group: String,
    pub comparison_group: String,
    pub ordered_levels: Vec<String>,
    pub cutpoint_prior_sd: f64,
    pub group_effect_prior_sd: f64,
    pub site_intercept_sd_prior_sd: f64,
    pub site_group_slope_sd_prior_sd: f64,
    pub patients: Vec<OrdinalGroupSitePatientData>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupSiteHierarchyModelIr {
    pub format: &'static str,
    pub version: u32,
    pub family: &'static str,
    pub reference_group: String,
    pub comparison_group: String,
    pub ordered_levels: Vec<String>,
    pub cutpoint_prior: &'static str,
    pub cutpoint_prior_sd: f64,
    pub group_effect_prior: &'static str,
    pub group_effect_prior_sd: f64,
    pub site_intercept_prior: &'static str,
    pub site_intercept_sd_prior_sd: f64,
    pub site_group_slope_prior: &'static str,
    pub site_group_slope_sd_prior_sd: f64,
    pub constraints: &'static str,
    pub likelihood: &'static str,
    pub group_probability_standardization: &'static str,
    pub observation_unit: &'static str,
    pub biological_unit: &'static str,
    pub backend_capability: BackendCapability,
    pub maturity: ModelMaturity,
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupSiteHierarchyResourceLimits {
    pub maximum_patients: u32,
    pub maximum_sites: u32,
    pub maximum_levels: u32,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupSiteHierarchyWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub model: OrdinalGroupSiteHierarchyModelIr,
    pub site_ids: Vec<String>,
    pub patients: Vec<OrdinalGroupSitePatientData>,
    pub sampling: NutsSamplingSpec,
    pub resources: OrdinalGroupSiteHierarchyResourceLimits,
    pub diagnostic_policy: DiagnosticPolicy,
}

impl OrdinalGroupSiteHierarchyWorkerRequest {
    pub fn new(
        spec: OrdinalGroupSiteHierarchySpec,
        sampling: NutsSamplingSpec,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        sampling.validate()?;
        let scales = [
            spec.cutpoint_prior_sd,
            spec.group_effect_prior_sd,
            spec.site_intercept_sd_prior_sd,
            spec.site_group_slope_sd_prior_sd,
        ];
        require_identifier(
            "ordinal site hierarchy reference_group",
            &spec.reference_group,
        )?;
        require_identifier(
            "ordinal site hierarchy comparison_group",
            &spec.comparison_group,
        )?;
        if spec.reference_group == spec.comparison_group
            || !(2..=8).contains(&spec.ordered_levels.len())
            || scales
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || !(32..=1_024).contains(&spec.patients.len())
            || !is_sha256(&environment_lock_sha256)
            || !is_sha256(&worker_sha256)
            || !is_worker_timeout(timeout_seconds)
        {
            return Err(BayesError::InvalidSpec(
                "ordinal site hierarchy controls or identities are invalid".into(),
            ));
        }
        for level in &spec.ordered_levels {
            require_identifier("ordinal site hierarchy level", level)?;
        }
        if spec.ordered_levels.iter().collect::<BTreeSet<_>>().len() != spec.ordered_levels.len() {
            return Err(BayesError::InvalidSpec(
                "ordinal site hierarchy levels are invalid".into(),
            ));
        }
        let mut patients = spec.patients;
        patients.sort_by(|left, right| left.patient_id.cmp(&right.patient_id));
        let mut patient_ids = BTreeSet::new();
        let mut site_groups = BTreeMap::<String, [usize; 2]>::new();
        let mut level_counts = vec![0_usize; spec.ordered_levels.len()];
        for patient in &patients {
            require_identifier("ordinal site hierarchy patient_id", &patient.patient_id)?;
            require_identifier("ordinal site hierarchy site_id", &patient.site_id)?;
            if !patient_ids.insert(patient.patient_id.as_str())
                || (patient.group != spec.reference_group && patient.group != spec.comparison_group)
                || patient.outcome_code as usize >= spec.ordered_levels.len()
            {
                return Err(BayesError::InvalidSpec(
                    "ordinal site hierarchy patient rows are invalid".into(),
                ));
            }
            let group_index = usize::from(patient.group == spec.comparison_group);
            site_groups.entry(patient.site_id.clone()).or_default()[group_index] += 1;
            level_counts[patient.outcome_code as usize] += 1;
        }
        if !(8..=64).contains(&site_groups.len())
            || site_groups
                .values()
                .any(|counts| counts[0] < 2 || counts[1] < 2)
            || level_counts.contains(&0)
        {
            return Err(BayesError::InvalidSpec(
                "ordinal site hierarchy requires 8-64 sites, two patients per group per site, and every level"
                    .into(),
            ));
        }
        let maximum_total_iterations = 400_000;
        if u64::from(sampling.chains)
            * (u64::from(sampling.tune_per_chain) + u64::from(sampling.draws_per_chain))
            > maximum_total_iterations
        {
            return Err(BayesError::InvalidSpec(
                "ordinal site hierarchy exceeds 400000 NUTS iterations".into(),
            ));
        }
        let site_ids = site_groups.into_keys().collect();
        Ok(Self {
            format: WORKER_REQUEST_FORMAT,
            version: WORKER_REQUEST_VERSION,
            backend: BackendContract::new(
                "pymc",
                PYMC_VERSION,
                environment_lock_sha256,
                worker_sha256,
            ),
            model: OrdinalGroupSiteHierarchyModelIr {
                format: "marklab.bayesian_model_ir",
                version: 1,
                family: "patient_proportional_odds_site_varying_group_regression",
                reference_group: spec.reference_group,
                comparison_group: spec.comparison_group,
                ordered_levels: spec.ordered_levels,
                cutpoint_prior: "ordered_normal",
                cutpoint_prior_sd: spec.cutpoint_prior_sd,
                group_effect_prior: "normal_global_log_odds_difference",
                group_effect_prior_sd: spec.group_effect_prior_sd,
                site_intercept_prior: "sum_zero_noncentered_normal",
                site_intercept_sd_prior_sd: spec.site_intercept_sd_prior_sd,
                site_group_slope_prior: "sum_zero_noncentered_normal",
                site_group_slope_sd_prior_sd: spec.site_group_slope_sd_prior_sd,
                constraints: "site_intercepts_and_site_group_slope_deviations_sum_zero",
                likelihood: "ordered_logistic_patient_outcome",
                group_probability_standardization: "equal_weight_sites",
                observation_unit: "one_complete_ordered_outcome_per_patient",
                biological_unit: "patient",
                backend_capability: BackendCapability::Nuts,
                maturity: ModelMaturity::Experimental,
            },
            site_ids,
            patients,
            sampling,
            resources: OrdinalGroupSiteHierarchyResourceLimits {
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
pub struct OrdinalSitePosterior {
    pub site_id: String,
    pub intercept: ScalarSummary,
    pub group_slope_deviation: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalGroupSiteHierarchyPosterior {
    pub global_group_log_odds_effect: ScalarSummary,
    pub site_intercept_sd: ScalarSummary,
    pub site_group_slope_sd: ScalarSummary,
    pub cutpoints: Vec<OrdinalCutpointPosterior>,
    pub sites: Vec<OrdinalSitePosterior>,
    pub levels: Vec<OrdinalLevelPosterior>,
    pub reference_expected_code: ScalarSummary,
    pub comparison_expected_code: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalGroupSiteHierarchyPosteriorPredictive {
    pub levels: Vec<OrdinalLevelPredictive>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalGroupSiteHierarchyWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: OrdinalGroupSiteHierarchyPosterior,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: OrdinalGroupSiteHierarchyPosteriorPredictive,
}

const CHECKS: OrdinalChecks = OrdinalChecks {
    summary_error: "ordinal site hierarchy posterior summary is invalid",
    cutpoint_error: "ordinal site hierarchy cutpoint order mismatch",
    level_error: "ordinal site hierarchy level order mismatch",
    observed_error: "ordinal site hierarchy predictive summary is invalid",
    predictive_error: "ordinal site hierarchy predictive summary is invalid",
    total_error: "ordinal site hierarchy probabilities do not sum to one",
};

impl OrdinalGroupSiteHierarchyWorkerResult {
    pub fn validate(
        &self,
        request: &OrdinalGroupSiteHierarchyWorkerRequest,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let levels = &request.model.ordered_levels;
        if self.format != "marklab.pymc_ordinal_group_site_hierarchy_worker_result"
            || self.version != 1
            || !self.backend.matches(&request.backend)
            || self.request_sha256 != request_sha256
            || self.posterior.cutpoints.len() + 1 != levels.len()
            || self.posterior.sites.len() != request.site_ids.len()
            || self.posterior.levels.len() != levels.len()
            || self.posterior_predictive.levels.len() != levels.len()
        {
            return Err(BayesError::WorkerContract(
                "ordinal site hierarchy result identity or dimensions mismatch".into(),
            ));
        }
        if !self.sampling.matches(&request.sampling) {
            return Err(BayesError::WorkerContract(
                "ordinal site hierarchy sampling counts mismatch".into(),
            ));
        }
        CHECKS.summary(
            &self.posterior.global_group_log_odds_effect,
            SummarySupport::Real,
        )?;
        for summary in [
            &self.posterior.site_intercept_sd,
            &self.posterior.site_group_slope_sd,
        ] {
            CHECKS.summary(
                summary,
                SummarySupport::Nonnegative {
                    maximum: f64::INFINITY,
                },
            )?;
            if summary.mean <= 0.0 {
                return Err(BayesError::WorkerContract(
                    "ordinal site hierarchy scale is invalid".into(),
                ));
            }
        }
        CHECKS.expected_codes(
            levels,
            &self.posterior.reference_expected_code,
            &self.posterior.comparison_expected_code,
        )?;
        for index in 0..self.posterior.cutpoints.len() {
            CHECKS.cutpoint(levels, &self.posterior.cutpoints, index)?;
        }
        for (site, site_id) in self.posterior.sites.iter().zip(&request.site_ids) {
            if site.site_id != *site_id {
                return Err(BayesError::WorkerContract(
                    "ordinal site hierarchy site order mismatch".into(),
                ));
            }
            CHECKS.summary(&site.intercept, SummarySupport::Real)?;
            CHECKS.summary(&site.group_slope_deviation, SummarySupport::Real)?;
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
        let diagnostics_pass =
            diagnostics_satisfy_policy(&self.diagnostics, &request.diagnostic_policy);
        if (self.fit_state == FitState::Complete) != diagnostics_pass {
            return Err(BayesError::WorkerContract(
                "ordinal site hierarchy fit state disagrees with diagnostics".into(),
            ));
        }
        Ok(())
    }

    pub fn into_result(
        self,
        request: OrdinalGroupSiteHierarchyWorkerRequest,
        input: OrdinalGroupSiteHierarchyInputIdentity,
    ) -> OrdinalGroupSiteHierarchyResult {
        OrdinalGroupSiteHierarchyResult {
            format: "marklab.bayesian_ordinal_group_site_hierarchy",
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
            claim_status: if self.fit_state == FitState::Complete {
                ClaimStatus::ExperimentalPatientOrdinalSiteVaryingGroupAssociation
            } else {
                ClaimStatus::DiagnosticOnlyNonconverged
            },
            request_sha256: self.request_sha256,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupSiteHierarchyInputIdentity {
    pub path: String,
    pub patient_data_sha256: String,
    pub patient_count: usize,
    pub site_count: usize,
    pub level_count: usize,
    pub reference_patients: usize,
    pub comparison_patients: usize,
}

#[derive(Debug, Serialize)]
pub struct OrdinalGroupSiteHierarchyResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub model: OrdinalGroupSiteHierarchyModelIr,
    pub input: OrdinalGroupSiteHierarchyInputIdentity,
    pub sampling: SamplingSummary,
    pub fit_state: FitState,
    pub posterior: OrdinalGroupSiteHierarchyPosterior,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: OrdinalGroupSiteHierarchyPosteriorPredictive,
    pub seed: u64,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_site_without_both_groups() {
        let mut patients = Vec::new();
        for site in 0..8 {
            for patient in 0..4 {
                patients.push(OrdinalGroupSitePatientData {
                    patient_id: format!("s{site}-a-{patient}"),
                    site_id: format!("s{site}"),
                    group: "MSS".into(),
                    outcome_code: (patient % 2) as u32,
                });
                patients.push(OrdinalGroupSitePatientData {
                    patient_id: format!("s{site}-b-{patient}"),
                    site_id: format!("s{site}"),
                    group: if site == 7 { "MSS" } else { "MSI" }.into(),
                    outcome_code: 2 + (patient % 2) as u32,
                });
            }
        }
        assert!(matches!(
            OrdinalGroupSiteHierarchyWorkerRequest::new(
                OrdinalGroupSiteHierarchySpec {
                    reference_group: "MSS".into(),
                    comparison_group: "MSI".into(),
                    ordered_levels: vec!["I".into(), "II".into(), "III".into(), "IV".into()],
                    cutpoint_prior_sd: 2.0,
                    group_effect_prior_sd: 2.0,
                    site_intercept_sd_prior_sd: 1.0,
                    site_group_slope_sd_prior_sd: 1.0,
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
            ),
            Err(BayesError::InvalidSpec(_))
        ));
    }
}
