use crate::is_worker_timeout;
use crate::validation::require_identifier;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::backend_versions::PYTHON_VERSION;
use crate::ClaimStatus;
use crate::{
    model::{PYMC_VERSION, WORKER_REQUEST_FORMAT, WORKER_REQUEST_VERSION},
    ordinal_group::{OrdinalCutpointPosterior, OrdinalLevelPosterior, OrdinalLevelPredictive},
    validation::{diagnostics_satisfy_policy, is_exact_name, is_sha256},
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
        if spec
            .ordered_levels
            .iter()
            .any(|level| !is_exact_name(level))
            || spec.ordered_levels.iter().collect::<BTreeSet<_>>().len()
                != spec.ordered_levels.len()
        {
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
            backend: BackendContract {
                name: "pymc",
                version: PYMC_VERSION,
                python_version: PYTHON_VERSION,
                environment_lock_sha256,
                worker_sha256,
            },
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
        let expected_draws =
            u64::from(request.sampling.chains) * u64::from(request.sampling.draws_per_chain);
        if self.sampling.completed_draws != expected_draws
            || self.sampling.chains != request.sampling.chains
            || self.sampling.tune_per_chain != request.sampling.tune_per_chain
            || self.sampling.draws_per_chain != request.sampling.draws_per_chain
        {
            return Err(BayesError::WorkerContract(
                "ordinal site hierarchy sampling counts mismatch".into(),
            ));
        }
        validate_summary(&self.posterior.global_group_log_odds_effect, None)?;
        for summary in [
            &self.posterior.site_intercept_sd,
            &self.posterior.site_group_slope_sd,
        ] {
            validate_summary(summary, Some((0.0, f64::INFINITY)))?;
            if summary.mean <= 0.0 {
                return Err(BayesError::WorkerContract(
                    "ordinal site hierarchy scale is invalid".into(),
                ));
            }
        }
        validate_summary(
            &self.posterior.reference_expected_code,
            Some((0.0, (levels.len() - 1) as f64)),
        )?;
        validate_summary(
            &self.posterior.comparison_expected_code,
            Some((0.0, (levels.len() - 1) as f64)),
        )?;
        let mut previous = f64::NEG_INFINITY;
        for (index, cutpoint) in self.posterior.cutpoints.iter().enumerate() {
            if cutpoint.lower_level != levels[index]
                || cutpoint.upper_level != levels[index + 1]
                || cutpoint.summary.mean <= previous
            {
                return Err(BayesError::WorkerContract(
                    "ordinal site hierarchy cutpoint order mismatch".into(),
                ));
            }
            validate_summary(&cutpoint.summary, None)?;
            previous = cutpoint.summary.mean;
        }
        for (site, site_id) in self.posterior.sites.iter().zip(&request.site_ids) {
            if site.site_id != *site_id {
                return Err(BayesError::WorkerContract(
                    "ordinal site hierarchy site order mismatch".into(),
                ));
            }
            validate_summary(&site.intercept, None)?;
            validate_summary(&site.group_slope_deviation, None)?;
        }
        let reference_count = request
            .patients
            .iter()
            .filter(|patient| patient.group == request.model.reference_group)
            .count() as f64;
        let comparison_count = request.patients.len() as f64 - reference_count;
        let mut reference_sum = 0.0;
        let mut comparison_sum = 0.0;
        for (index, ((posterior, predictive), level)) in self
            .posterior
            .levels
            .iter()
            .zip(&self.posterior_predictive.levels)
            .zip(levels)
            .enumerate()
        {
            if posterior.level != *level || predictive.level != *level {
                return Err(BayesError::WorkerContract(
                    "ordinal site hierarchy level order mismatch".into(),
                ));
            }
            validate_summary(&posterior.reference_probability, Some((0.0, 1.0)))?;
            validate_summary(&posterior.comparison_probability, Some((0.0, 1.0)))?;
            validate_summary(
                &posterior.difference_comparison_minus_reference,
                Some((-1.0, 1.0)),
            )?;
            reference_sum += posterior.reference_probability.mean;
            comparison_sum += posterior.comparison_probability.mean;
            let observed_reference = request
                .patients
                .iter()
                .filter(|patient| {
                    patient.group == request.model.reference_group
                        && patient.outcome_code as usize == index
                })
                .count() as f64
                / reference_count;
            let observed_comparison = request
                .patients
                .iter()
                .filter(|patient| {
                    patient.group == request.model.comparison_group
                        && patient.outcome_code as usize == index
                })
                .count() as f64
                / comparison_count;
            if (predictive.observed_reference_proportion - observed_reference).abs() > 1e-12
                || (predictive.observed_comparison_proportion - observed_comparison).abs() > 1e-12
                || [
                    predictive.replicated_reference_proportion_mean,
                    predictive.replicated_comparison_proportion_mean,
                    predictive.probability_absolute_replication_error_at_least_observed,
                ]
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            {
                return Err(BayesError::WorkerContract(
                    "ordinal site hierarchy predictive summary is invalid".into(),
                ));
            }
        }
        if (reference_sum - 1.0).abs() > 1e-6 || (comparison_sum - 1.0).abs() > 1e-6 {
            return Err(BayesError::WorkerContract(
                "ordinal site hierarchy probabilities do not sum to one".into(),
            ));
        }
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

fn validate_summary(
    summary: &ScalarSummary,
    support: Option<(f64, f64)>,
) -> Result<(), BayesError> {
    if ![
        summary.mean,
        summary.sd,
        summary.interval_lower,
        summary.interval_upper,
    ]
    .iter()
    .all(|value| value.is_finite())
        || summary.sd <= 0.0
        || summary.interval_lower > summary.interval_upper
        || support.is_some_and(|(lower, upper)| {
            summary.mean < lower
                || summary.mean > upper
                || summary.interval_lower < lower
                || summary.interval_upper > upper
        })
    {
        return Err(BayesError::WorkerContract(
            "ordinal site hierarchy posterior summary is invalid".into(),
        ));
    }
    Ok(())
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
