use crate::is_worker_timeout;
use crate::validation::require_identifier;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ClaimStatus;
use crate::{
    model::{PYMC_VERSION, WORKER_REQUEST_FORMAT, WORKER_REQUEST_VERSION},
    validation::{diagnostics_satisfy_policy, is_sha256, validate_scalar_summary, SummarySupport},
    BackendContract, BayesError, DiagnosticPolicy, FitState, NutsSamplingSpec,
    PosteriorDiagnostics, SamplingSummary, ScalarSummary, WorkerBackend,
};
use marklab_core::backend::BackendCapability;
use marklab_core::backend::ModelMaturity;

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupPatientData {
    pub patient_id: String,
    pub group: String,
    pub outcome_code: u32,
}

/// Proportional-odds ordinal outcomes with a comparison-group effect.
///
/// For comparison indicator `g_i`, the likelihood satisfies
/// `P(y_i <= k) = sigmoid(c_k - beta * g_i)`. The `K - 1` cutpoints use normal
/// prior densities with means evenly spaced from -1.5 to 1.5, SD
/// `cutpoint_prior_sd`, and an ordering constraint. The group effect has prior
/// `beta ~ Normal(0, group_effect_prior_sd)`; a positive effect shifts probability
/// toward higher levels. The cutpoints supply the intercept, so there is no
/// separate intercept parameter. Outcomes follow the order in `ordered_levels`.
#[derive(Clone, Debug)]
pub struct OrdinalGroupSpec {
    pub reference_group: String,
    pub comparison_group: String,
    pub ordered_levels: Vec<String>,
    pub cutpoint_prior_sd: f64,
    pub group_effect_prior_sd: f64,
    pub patients: Vec<OrdinalGroupPatientData>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupModelIr {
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
    pub intercept: &'static str,
    pub likelihood: &'static str,
    pub proportional_odds_assumption: bool,
    pub observation_unit: &'static str,
    pub biological_unit: &'static str,
    pub backend_capability: BackendCapability,
    pub maturity: ModelMaturity,
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupResourceLimits {
    pub maximum_patients: u32,
    pub maximum_levels: u32,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub model: OrdinalGroupModelIr,
    pub patients: Vec<OrdinalGroupPatientData>,
    pub sampling: NutsSamplingSpec,
    pub resources: OrdinalGroupResourceLimits,
    pub diagnostic_policy: DiagnosticPolicy,
}

impl OrdinalGroupWorkerRequest {
    pub fn new(
        spec: OrdinalGroupSpec,
        sampling: NutsSamplingSpec,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        sampling.validate()?;
        require_identifier("ordinal-group reference_group", &spec.reference_group)?;
        require_identifier("ordinal-group comparison_group", &spec.comparison_group)?;
        if spec.reference_group == spec.comparison_group
            || !(2..=8).contains(&spec.ordered_levels.len())
            || !spec.cutpoint_prior_sd.is_finite()
            || spec.cutpoint_prior_sd <= 0.0
            || !spec.group_effect_prior_sd.is_finite()
            || spec.group_effect_prior_sd <= 0.0
            || !(8..=512).contains(&spec.patients.len())
            || !is_sha256(&environment_lock_sha256)
            || !is_sha256(&worker_sha256)
            || !is_worker_timeout(timeout_seconds)
        {
            return Err(BayesError::InvalidSpec(
                "ordinal-group controls or identities are invalid".into(),
            ));
        }
        for level in &spec.ordered_levels {
            require_identifier("ordinal-group ordered level", level)?;
        }
        if spec.ordered_levels.iter().collect::<BTreeSet<_>>().len() != spec.ordered_levels.len() {
            return Err(BayesError::InvalidSpec(
                "ordinal-group ordered levels are invalid".into(),
            ));
        }
        let mut patients = spec.patients;
        patients.sort_by(|left, right| left.patient_id.cmp(&right.patient_id));
        let mut patient_ids = BTreeSet::new();
        let mut group_counts = BTreeMap::new();
        let mut level_counts = vec![0_usize; spec.ordered_levels.len()];
        for patient in &patients {
            require_identifier("ordinal-group patient_id", &patient.patient_id)?;
            if !patient_ids.insert(patient.patient_id.as_str())
                || (patient.group != spec.reference_group && patient.group != spec.comparison_group)
                || patient.outcome_code as usize >= spec.ordered_levels.len()
            {
                return Err(BayesError::InvalidSpec(
                    "ordinal-group patient rows are invalid".into(),
                ));
            }
            *group_counts
                .entry(patient.group.as_str())
                .or_insert(0_usize) += 1;
            level_counts[patient.outcome_code as usize] += 1;
        }
        if group_counts
            .get(spec.reference_group.as_str())
            .copied()
            .unwrap_or(0)
            < 4
            || group_counts
                .get(spec.comparison_group.as_str())
                .copied()
                .unwrap_or(0)
                < 4
            || level_counts.contains(&0)
        {
            return Err(BayesError::InvalidSpec(
                "ordinal-group requires four patients per group and every level observed".into(),
            ));
        }
        let maximum_total_iterations = 400_000;
        if u64::from(sampling.chains)
            * (u64::from(sampling.tune_per_chain) + u64::from(sampling.draws_per_chain))
            > maximum_total_iterations
        {
            return Err(BayesError::InvalidSpec(
                "ordinal-group exceeds 400000 NUTS iterations".into(),
            ));
        }
        Ok(Self {
            format: WORKER_REQUEST_FORMAT,
            version: WORKER_REQUEST_VERSION,
            backend: BackendContract::new(
                "pymc",
                PYMC_VERSION,
                environment_lock_sha256,
                worker_sha256,
            ),
            model: OrdinalGroupModelIr {
                format: "marklab.bayesian_model_ir",
                version: 1,
                family: "patient_proportional_odds_group_regression",
                reference_group: spec.reference_group,
                comparison_group: spec.comparison_group,
                ordered_levels: spec.ordered_levels,
                cutpoint_prior: "ordered_normal",
                cutpoint_prior_sd: spec.cutpoint_prior_sd,
                group_effect_prior: "normal_log_odds_difference",
                group_effect_prior_sd: spec.group_effect_prior_sd,
                intercept: "none_cutpoints_own_baseline_location",
                likelihood: "ordered_logistic_patient_outcome",
                proportional_odds_assumption: true,
                observation_unit: "one_complete_ordered_outcome_per_patient",
                biological_unit: "patient",
                backend_capability: BackendCapability::Nuts,
                maturity: ModelMaturity::Experimental,
            },
            patients,
            sampling,
            resources: OrdinalGroupResourceLimits {
                maximum_patients: 512,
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
pub struct OrdinalCutpointPosterior {
    pub lower_level: String,
    pub upper_level: String,
    #[serde(flatten)]
    pub summary: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalLevelPosterior {
    pub level: String,
    pub reference_probability: ScalarSummary,
    pub comparison_probability: ScalarSummary,
    pub difference_comparison_minus_reference: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalGroupPosterior {
    pub group_log_odds_effect: ScalarSummary,
    pub cutpoints: Vec<OrdinalCutpointPosterior>,
    pub levels: Vec<OrdinalLevelPosterior>,
    pub reference_expected_code: ScalarSummary,
    pub comparison_expected_code: ScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalLevelPredictive {
    pub level: String,
    pub observed_reference_proportion: f64,
    pub observed_comparison_proportion: f64,
    pub replicated_reference_proportion_mean: f64,
    pub replicated_comparison_proportion_mean: f64,
    pub probability_absolute_replication_error_at_least_observed: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalGroupPosteriorPredictive {
    pub levels: Vec<OrdinalLevelPredictive>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalGroupWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: OrdinalGroupPosterior,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: OrdinalGroupPosteriorPredictive,
}

/// The three ordinal workers share the same category summaries. Their error messages
/// identify which worker contract failed.
pub(crate) struct OrdinalChecks {
    pub summary_error: &'static str,
    pub cutpoint_error: &'static str,
    pub level_error: &'static str,
    pub observed_error: &'static str,
    pub predictive_error: &'static str,
    pub total_error: &'static str,
}

impl OrdinalChecks {
    pub(crate) fn summary(
        &self,
        value: &ScalarSummary,
        support: SummarySupport,
    ) -> Result<(), BayesError> {
        validate_scalar_summary(value, support, self.summary_error)
    }

    pub(crate) fn expected_codes(
        &self,
        levels: &[String],
        reference: &ScalarSummary,
        comparison: &ScalarSummary,
    ) -> Result<(), BayesError> {
        for code in [reference, comparison] {
            self.summary(
                code,
                SummarySupport::Nonnegative {
                    maximum: (levels.len() - 1) as f64,
                },
            )?;
        }
        Ok(())
    }

    pub(crate) fn cutpoint(
        &self,
        levels: &[String],
        cutpoints: &[OrdinalCutpointPosterior],
        index: usize,
    ) -> Result<(), BayesError> {
        let point = &cutpoints[index];
        if point.lower_level != levels[index]
            || point.upper_level != levels[index + 1]
            || (index > 0 && point.summary.mean <= cutpoints[index - 1].summary.mean)
        {
            return Err(BayesError::WorkerContract(self.cutpoint_error.into()));
        }
        self.summary(&point.summary, SummarySupport::Real)
    }

    /// The caller has checked both result lengths against the ordered levels.
    pub(crate) fn levels<'a>(
        &self,
        levels: &[String],
        groups: [&str; 2],
        patients: impl Iterator<Item = (&'a str, u32)>,
        posterior: &[OrdinalLevelPosterior],
        predictive: &[OrdinalLevelPredictive],
    ) -> Result<(), BayesError> {
        // Both the plain and site models compare observed proportions over patients.
        let mut counts = vec![[0usize; 2]; levels.len()];
        let mut totals = [0usize; 2];
        for (group, code) in patients {
            let Some(column) = groups.iter().position(|&label| label == group) else {
                return Err(BayesError::WorkerContract(self.observed_error.into()));
            };
            let Some(count) = counts.get_mut(code as usize) else {
                return Err(BayesError::WorkerContract(self.observed_error.into()));
            };
            count[column] += 1;
            totals[column] += 1;
        }
        if totals.contains(&0) {
            return Err(BayesError::WorkerContract(self.observed_error.into()));
        }

        let mut sums = [0.0; 2];
        for (index, level) in levels.iter().enumerate() {
            let estimate = &posterior[index];
            let check = &predictive[index];
            if estimate.level != *level || check.level != *level {
                return Err(BayesError::WorkerContract(self.level_error.into()));
            }
            self.summary(&estimate.reference_probability, SummarySupport::Unit)?;
            self.summary(&estimate.comparison_probability, SummarySupport::Unit)?;
            self.summary(
                &estimate.difference_comparison_minus_reference,
                SummarySupport::Difference,
            )?;
            sums[0] += estimate.reference_probability.mean;
            sums[1] += estimate.comparison_probability.mean;

            let observed = [
                check.observed_reference_proportion,
                check.observed_comparison_proportion,
            ];
            for (column, value) in observed.into_iter().enumerate() {
                let expected = counts[index][column] as f64 / totals[column] as f64;
                if !(0.0..=1.0).contains(&value) || (value - expected).abs() > 1e-12 {
                    return Err(BayesError::WorkerContract(self.observed_error.into()));
                }
            }
            if [
                check.replicated_reference_proportion_mean,
                check.replicated_comparison_proportion_mean,
                check.probability_absolute_replication_error_at_least_observed,
            ]
            .iter()
            .any(|value| !(0.0..=1.0).contains(value))
            {
                return Err(BayesError::WorkerContract(self.predictive_error.into()));
            }
        }
        if sums.into_iter().any(|sum| (sum - 1.0).abs() > 1e-6) {
            return Err(BayesError::WorkerContract(self.total_error.into()));
        }
        Ok(())
    }
}

const CHECKS: OrdinalChecks = OrdinalChecks {
    summary_error: "ordinal-group posterior summary is invalid",
    cutpoint_error: "ordinal-group cutpoint order mismatch",
    level_error: "ordinal-group level order mismatch",
    observed_error: "ordinal-group predictive summaries are invalid",
    predictive_error: "ordinal-group predictive summaries are invalid",
    total_error: "ordinal-group category probabilities do not sum to one",
};

impl OrdinalGroupWorkerResult {
    pub fn validate(
        &self,
        request: &OrdinalGroupWorkerRequest,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let levels = &request.model.ordered_levels;
        if self.format != "marklab.pymc_ordinal_group_worker_result"
            || self.version != 1
            || !self.backend.matches(&request.backend)
            || self.request_sha256 != request_sha256
            || self.posterior.cutpoints.len() + 1 != levels.len()
            || self.posterior.levels.len() != levels.len()
            || self.posterior_predictive.levels.len() != levels.len()
        {
            return Err(BayesError::WorkerContract(
                "ordinal-group result identity or dimensions mismatch".into(),
            ));
        }
        if !self.sampling.matches(&request.sampling) {
            return Err(BayesError::WorkerContract(
                "ordinal-group sampling counts mismatch".into(),
            ));
        }
        CHECKS.summary(&self.posterior.group_log_odds_effect, SummarySupport::Real)?;
        CHECKS.expected_codes(
            levels,
            &self.posterior.reference_expected_code,
            &self.posterior.comparison_expected_code,
        )?;
        for index in 0..self.posterior.cutpoints.len() {
            CHECKS.cutpoint(levels, &self.posterior.cutpoints, index)?;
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
                "ordinal-group fit state disagrees with diagnostics".into(),
            ));
        }
        Ok(())
    }

    pub fn into_result(
        self,
        request: OrdinalGroupWorkerRequest,
        input: OrdinalGroupInputIdentity,
    ) -> OrdinalGroupResult {
        OrdinalGroupResult {
            format: "marklab.bayesian_ordinal_group",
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
                ClaimStatus::ExperimentalPatientOrdinalGroupAssociation
            } else {
                ClaimStatus::DiagnosticOnlyNonconverged
            },
            request_sha256: self.request_sha256,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct OrdinalGroupInputIdentity {
    pub path: String,
    pub patient_data_sha256: String,
    pub patient_count: usize,
    pub level_count: usize,
    pub reference_patients: usize,
    pub comparison_patients: usize,
}

#[derive(Debug, Serialize)]
pub struct OrdinalGroupResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub model: OrdinalGroupModelIr,
    pub input: OrdinalGroupInputIdentity,
    pub sampling: SamplingSummary,
    pub fit_state: FitState,
    pub posterior: OrdinalGroupPosterior,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: OrdinalGroupPosteriorPredictive,
    pub seed: u64,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_an_unobserved_ordered_level() {
        let patients = (0..8)
            .map(|index| OrdinalGroupPatientData {
                patient_id: format!("p-{index}"),
                group: if index < 4 { "MSS" } else { "MSI" }.into(),
                outcome_code: (index % 2) as u32,
            })
            .collect();
        assert!(matches!(
            OrdinalGroupWorkerRequest::new(
                OrdinalGroupSpec {
                    reference_group: "MSS".into(),
                    comparison_group: "MSI".into(),
                    ordered_levels: vec!["I".into(), "II".into(), "III".into()],
                    cutpoint_prior_sd: 2.0,
                    group_effect_prior_sd: 2.0,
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
