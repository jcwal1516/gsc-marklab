use crate::is_worker_timeout;
use crate::validation::is_sha256;
use crate::validation::require_identifier;
use crate::validation::{
    all_finite as finite, claim_if_complete, diagnostics_in_range, differs_from_observed,
    validate_fit_state, validate_mcse_summary, SummarySupport,
};

use serde::{Deserialize, Serialize};

use crate::ClaimStatus;
use crate::{
    hierarchical::{
        check_result_size, declared_output_bytes, GaussianHierarchyInputIdentity, HalfNormalPrior,
        HierarchicalPatientData, NormalPrior, ObservedPatientMeans, PartialPoolingSummary,
    },
    model::{
        pymc_contract, BackendContract, DiagnosticPolicy, WorkerResourceLimits, MODEL_FORMAT,
        MODEL_VERSION, WORKER_REQUEST_FORMAT, WORKER_REQUEST_VERSION,
    },
    BayesError, FitState, McseScalarSummary, NutsSamplingSpec, PosteriorDiagnostics,
    SamplingSummary, WorkerBackend,
};
use marklab_core::backend::BackendCapability;
use marklab_core::backend::ModelMaturity;

/// Student-t observations nested in patients with an inferred finite observation SD.
///
/// The likelihood is `y_ij ~ StudentT(nu, mu_j, scale)`, where
/// `scale = sigma_obs * sqrt((nu - 2) / nu)` and `mu_j = mu + tau * z_j` with
/// independent `z_j ~ Normal(0, 1)`. Priors are
/// `mu ~ Normal(global_prior_mean, global_prior_sd)`,
/// `tau ~ HalfNormal(between_patient_sd_prior)`,
/// `sigma_obs ~ HalfNormal(observation_sd_prior)`, and
/// `nu = 2 + Exponential(rate = degrees_of_freedom_excess_rate)`.
/// Normal scale arguments are SDs; half-normal scales are underlying normal SDs.
/// PyMC samples `sigma_obs`; NumPyro samples the likelihood scale and includes
/// the change-of-variables density for the same prior on `sigma_obs`.
#[derive(Clone, Debug)]
pub struct StudentTHierarchySpec {
    pub global_prior_mean: f64,
    pub global_prior_sd: f64,
    pub between_patient_sd_prior: f64,
    pub observation_sd_prior: f64,
    pub degrees_of_freedom_excess_rate: f64,
    pub patients: Vec<HierarchicalPatientData>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StudentTLikelihood {
    pub family: &'static str,
    pub observation_sd_prior: HalfNormalPrior,
    pub degrees_of_freedom: &'static str,
    pub degrees_of_freedom_excess_prior: &'static str,
    pub degrees_of_freedom_excess_rate: f64,
    pub finite_variance_floor: f64,
    pub link: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct StudentTHierarchyModelIr {
    pub format: &'static str,
    pub version: u32,
    pub family: &'static str,
    pub global_mean_prior: NormalPrior,
    pub between_patient_sd_prior: HalfNormalPrior,
    pub patient_effect_parameterization: &'static str,
    pub likelihood: StudentTLikelihood,
    pub observation_unit: &'static str,
    pub biological_unit: &'static str,
    pub hierarchy: [&'static str; 1],
    pub spatial_component: &'static str,
    pub posterior_predictive_statistics: [&'static str; 3],
    pub backend_capability: BackendCapability,
    pub maturity: ModelMaturity,
}

#[derive(Clone, Debug, Serialize)]
pub struct StudentTHierarchyWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub model: StudentTHierarchyModelIr,
    pub patients: Vec<HierarchicalPatientData>,
    pub sampling: NutsSamplingSpec,
    pub resources: WorkerResourceLimits,
    pub diagnostic_policy: DiagnosticPolicy,
}

impl StudentTHierarchyWorkerRequest {
    pub fn new(
        mut spec: StudentTHierarchySpec,
        sampling: NutsSamplingSpec,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        if !spec.global_prior_mean.is_finite()
            || [
                spec.global_prior_sd,
                spec.between_patient_sd_prior,
                spec.observation_sd_prior,
                spec.degrees_of_freedom_excess_rate,
            ]
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || spec.patients.len() < 3
            || !is_sha256(&environment_lock_sha256)
            || !is_sha256(&worker_sha256)
            || !is_worker_timeout(timeout_seconds)
        {
            return Err(BayesError::InvalidSpec(
                "Student-t hierarchy priors, patients, identities, or timeout are invalid".into(),
            ));
        }
        spec.patients
            .sort_by(|left, right| left.patient_id.cmp(&right.patient_id));
        let mut observations = 0_usize;
        for (index, patient) in spec.patients.iter().enumerate() {
            require_identifier("Student-t hierarchy patient_id", &patient.patient_id)?;
            if (index > 0 && spec.patients[index - 1].patient_id == patient.patient_id)
                || patient.observations.len() < 2
                || patient.observations.iter().any(|value| !value.is_finite())
            {
                return Err(BayesError::InvalidSpec(
                    "Student-t hierarchy patient rows are invalid".into(),
                ));
            }
            observations = observations
                .checked_add(patient.observations.len())
                .ok_or_else(|| BayesError::InvalidSpec("observation count overflow".into()))?;
        }
        if observations > 100_000 {
            return Err(BayesError::InvalidSpec(
                "observation count exceeds 100000".into(),
            ));
        }
        sampling.validate()?;
        let maximum_total_iterations = 800_000;
        if sampling.total_iterations() > maximum_total_iterations {
            return Err(BayesError::InvalidSpec(
                "Student-t hierarchy exceeds 800000 NUTS iterations".into(),
            ));
        }
        let maximum_output_bytes = declared_output_bytes(&spec.patients);
        Ok(Self {
            format: WORKER_REQUEST_FORMAT,
            version: WORKER_REQUEST_VERSION,
            backend: pymc_contract(environment_lock_sha256, worker_sha256),
            model: StudentTHierarchyModelIr {
                format: MODEL_FORMAT,
                version: MODEL_VERSION,
                family: "student_t_patient_varying_intercept",
                global_mean_prior: NormalPrior {
                    family: "normal",
                    mean: spec.global_prior_mean,
                    sd: spec.global_prior_sd,
                    rationale: "user_supplied",
                },
                between_patient_sd_prior: HalfNormalPrior {
                    family: "half_normal",
                    sd: spec.between_patient_sd_prior,
                    support: "positive",
                    rationale: "user_supplied",
                },
                patient_effect_parameterization: "noncentered",
                likelihood: StudentTLikelihood {
                    family: "student_t_inferred_scale_and_degrees_of_freedom",
                    observation_sd_prior: HalfNormalPrior {
                        family: "half_normal",
                        sd: spec.observation_sd_prior,
                        support: "positive",
                        rationale: "user_supplied",
                    },
                    degrees_of_freedom: "two_plus_positive_excess",
                    degrees_of_freedom_excess_prior: "exponential_rate",
                    degrees_of_freedom_excess_rate: spec.degrees_of_freedom_excess_rate,
                    finite_variance_floor: 2.0,
                    link: "identity",
                },
                observation_unit: "patient_nested_scalar_observation",
                biological_unit: "patient",
                hierarchy: ["patient"],
                spatial_component: "none",
                posterior_predictive_statistics: [
                    "global_mean",
                    "patient_mean_sd",
                    "maximum_absolute_residual",
                ],
                backend_capability: BackendCapability::Nuts,
                maturity: ModelMaturity::Experimental,
            },
            patients: spec.patients,
            sampling,
            resources: WorkerResourceLimits {
                maximum_observations: 100_000,
                maximum_total_iterations,
                maximum_output_bytes,
                timeout_seconds,
            },
            diagnostic_policy: DiagnosticPolicy::default(),
        })
    }

    /// Fails if this request's result could pass the worker output limit.
    pub fn check_result_size(&self) -> Result<(), BayesError> {
        check_result_size(&self.patients)
    }

    pub fn observation_count(&self) -> usize {
        self.patients
            .iter()
            .map(|patient| patient.observations.len())
            .sum()
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StudentTHierarchyPosterior {
    pub global_mean: McseScalarSummary,
    pub between_patient_sd: McseScalarSummary,
    pub observation_sd: McseScalarSummary,
    pub degrees_of_freedom: McseScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StudentTHierarchyPosteriorPredictive {
    pub observed_global_mean: f64,
    pub replicated_global_mean_mean: f64,
    pub replicated_global_mean_sd: f64,
    pub observed_patient_mean_sd: f64,
    pub replicated_patient_mean_sd_mean: f64,
    pub observed_maximum_absolute_residual: f64,
    pub replicated_maximum_absolute_residual_mean: f64,
    pub probability_replicated_maximum_absolute_residual_at_least_observed: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StudentTHierarchyWorkerResult {
    pub(crate) format: String,
    pub(crate) version: u32,
    pub backend: WorkerBackend,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: StudentTHierarchyPosterior,
    pub partial_pooling: Vec<PartialPoolingSummary>,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: StudentTHierarchyPosteriorPredictive,
}

impl StudentTHierarchyWorkerResult {
    pub fn validate(
        &self,
        request: &StudentTHierarchyWorkerRequest,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        self.validate_for_backend(
            request,
            request_sha256,
            "marklab.pymc_student_t_hierarchy_worker_result",
            &request.backend,
        )
    }

    pub(crate) fn validate_for_backend(
        &self,
        request: &StudentTHierarchyWorkerRequest,
        request_sha256: &str,
        result_format: &str,
        backend: &BackendContract,
    ) -> Result<(), BayesError> {
        if self.format != result_format
            || self.version != 1
            || !self.backend.matches(backend)
            || self.request_sha256 != request_sha256
            || self.partial_pooling.len() != request.patients.len()
        {
            return Err(BayesError::WorkerContract(
                "Student-t hierarchy result identity or dimensions mismatch".into(),
            ));
        }
        for summary in [
            &self.posterior.global_mean,
            &self.posterior.between_patient_sd,
            &self.posterior.observation_sd,
            &self.posterior.degrees_of_freedom,
        ] {
            validate_summary(summary)?;
        }
        if self.posterior.between_patient_sd.mean <= 0.0
            || self.posterior.observation_sd.mean <= 0.0
            || self.posterior.degrees_of_freedom.mean <= 2.0
            || self.posterior.degrees_of_freedom.interval_lower <= 2.0
        {
            return Err(BayesError::WorkerContract(
                "Student-t posterior constraints are invalid".into(),
            ));
        }
        if !self.sampling.matches(&request.sampling) {
            return Err(BayesError::WorkerContract(
                "Student-t hierarchy sampling counts mismatch".into(),
            ));
        }
        for (summary, patient) in self.partial_pooling.iter().zip(&request.patients) {
            if !summary.matches(patient) {
                return Err(BayesError::WorkerContract(
                    "Student-t partial-pooling summary is invalid".into(),
                ));
            }
        }
        if !finite(&[
            self.posterior_predictive.observed_global_mean,
            self.posterior_predictive.replicated_global_mean_mean,
            self.posterior_predictive.replicated_global_mean_sd,
            self.posterior_predictive.observed_patient_mean_sd,
            self.posterior_predictive.replicated_patient_mean_sd_mean,
            self.posterior_predictive.observed_maximum_absolute_residual,
            self.posterior_predictive
                .replicated_maximum_absolute_residual_mean,
            self.posterior_predictive
                .probability_replicated_maximum_absolute_residual_at_least_observed,
        ]) || !diagnostics_in_range(&self.diagnostics)
            || !(0.0..=1.0).contains(
                &self
                    .posterior_predictive
                    .probability_replicated_maximum_absolute_residual_at_least_observed,
            )
        {
            return Err(BayesError::WorkerContract(
                "Student-t diagnostics or posterior predictive result is invalid".into(),
            ));
        }
        let observed = ObservedPatientMeans::new(&request.patients);
        let observed_maximum_absolute_residual = request
            .patients
            .iter()
            .zip(&observed.patient_means)
            .flat_map(|(patient, mean)| {
                patient
                    .observations
                    .iter()
                    .map(move |value| (value - mean).abs())
            })
            .fold(0.0_f64, f64::max);
        if differs_from_observed(
            self.posterior_predictive.observed_global_mean,
            observed.global_mean,
        ) || differs_from_observed(
            self.posterior_predictive.observed_patient_mean_sd,
            observed.patient_mean_sd,
        ) || differs_from_observed(
            self.posterior_predictive.observed_maximum_absolute_residual,
            observed_maximum_absolute_residual,
        ) {
            return Err(BayesError::WorkerContract(
                "Student-t posterior predictive changed observed summaries".into(),
            ));
        }
        validate_fit_state(
            self.fit_state,
            &self.diagnostics,
            &request.diagnostic_policy,
            "Student-t fit state disagrees with diagnostics",
        )
    }

    pub fn into_result(
        self,
        request: StudentTHierarchyWorkerRequest,
        input: GaussianHierarchyInputIdentity,
    ) -> StudentTHierarchyResult {
        StudentTHierarchyResult {
            format: "marklab.bayesian_student_t_hierarchy",
            version: 1,
            backend: self.backend,
            model: request.model,
            input,
            sampling: self.sampling,
            fit_state: self.fit_state,
            posterior: self.posterior,
            partial_pooling: self.partial_pooling,
            diagnostics: self.diagnostics,
            posterior_predictive: self.posterior_predictive,
            seed: request.sampling.seed,
            claim_status: claim_if_complete(
                self.fit_state,
                ClaimStatus::ExperimentalRobustHierarchy,
            ),
            request_sha256: self.request_sha256,
        }
    }
}

fn validate_summary(summary: &McseScalarSummary) -> Result<(), BayesError> {
    validate_mcse_summary(
        summary,
        SummarySupport::Real,
        "Student-t posterior summary is invalid",
    )
}

#[derive(Debug, Serialize)]
pub struct StudentTHierarchyResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub model: StudentTHierarchyModelIr,
    pub input: GaussianHierarchyInputIdentity,
    pub sampling: SamplingSummary,
    pub fit_state: FitState,
    pub posterior: StudentTHierarchyPosterior,
    pub partial_pooling: Vec<PartialPoolingSummary>,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: StudentTHierarchyPosteriorPredictive,
    pub seed: u64,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonreplicated_patient() {
        let patients = vec![
            ("a", vec![0.0, 0.1]),
            ("b", vec![1.0]),
            ("c", vec![2.0, 2.1]),
        ]
        .into_iter()
        .map(|(patient_id, observations)| HierarchicalPatientData {
            patient_id: patient_id.into(),
            observations,
        })
        .collect();
        let error = StudentTHierarchyWorkerRequest::new(
            StudentTHierarchySpec {
                global_prior_mean: 0.0,
                global_prior_sd: 1.0,
                between_patient_sd_prior: 1.0,
                observation_sd_prior: 1.0,
                degrees_of_freedom_excess_rate: 0.1,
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
        .expect_err("nonreplicated patient");
        assert!(error.to_string().contains("patient rows"));
    }
}
