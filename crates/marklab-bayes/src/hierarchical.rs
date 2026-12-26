use crate::is_worker_timeout;
use crate::validation::require_identifier;
use crate::validation::{
    all_finite as finite, diagnostics_in_range, differs_from_observed, experimental_claim,
    mean_and_sample_sd, validate_fit_state, validate_mcse_summary, SummarySupport,
};

use serde::{Deserialize, Serialize};

use crate::ClaimStatus;
use crate::{
    model::{
        pymc_contract, BackendContract, DiagnosticPolicy, WorkerResourceLimits, MODEL_FORMAT,
        MODEL_VERSION, WORKER_REQUEST_FORMAT, WORKER_REQUEST_VERSION,
    },
    BayesError, FitState, McseScalarSummary, NutsSamplingSpec, PosteriorDiagnostics,
    SamplingSummary, WorkerBackend,
};
use marklab_core::backend::BackendCapability;
use marklab_core::backend::ModelMaturity;

const MIB: u64 = 1_048_576;
/// The CLI stops reading a worker's standard output here (src/bin/marklab/worker_process.rs).
pub(crate) const MAXIMUM_WORKER_RESULT_BYTES: u64 = 16 * MIB;
/// More than either hierarchy's result takes on either backend without its patient rows.
pub(crate) const RESULT_ENVELOPE_BYTES: u64 = 4_096;

/// Python's `json.dumps` writes every non-ASCII UTF-16 unit as a six-byte escape.
pub(crate) fn python_json_bytes(value: &impl Serialize) -> u64 {
    serde_json::to_string(value)
        .expect("strings and finite numbers serialize")
        .chars()
        .map(|character| match character.is_ascii() {
            true => 1,
            false => 6 * character.len_utf16() as u64,
        })
        .sum()
}

fn maximum_result_bytes(patients: &[HierarchicalPatientData]) -> u64 {
    let rows = patients
        .iter()
        .map(|patient| python_json_bytes(&PartialPoolingSummary::longest(patient)) + 1)
        .sum::<u64>();
    RESULT_ENVELOPE_BYTES + rows
}

pub(crate) fn declared_output_bytes(patients: &[HierarchicalPatientData]) -> u64 {
    maximum_result_bytes(patients).clamp(15 * MIB, MAXIMUM_WORKER_RESULT_BYTES)
}

pub(crate) fn check_result_size(patients: &[HierarchicalPatientData]) -> Result<(), BayesError> {
    let bytes = maximum_result_bytes(patients);
    if bytes > MAXIMUM_WORKER_RESULT_BYTES {
        return Err(BayesError::InvalidSpec(format!(
            "a result for {} patients can take {:.1} MiB, more than the {} MiB a worker may return",
            patients.len(),
            bytes as f64 / MIB as f64,
            MAXIMUM_WORKER_RESULT_BYTES / MIB
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct HierarchicalPatientData {
    pub patient_id: String,
    pub observations: Vec<f64>,
}

impl HierarchicalPatientData {
    pub(crate) fn observed_mean(&self) -> f64 {
        self.observations.iter().sum::<f64>() / self.observations.len() as f64
    }
}

pub(crate) struct ObservedPatientMeans {
    pub(crate) global_mean: f64,
    pub(crate) patient_means: Vec<f64>,
    pub(crate) patient_mean_sd: f64,
}

impl ObservedPatientMeans {
    pub(crate) fn new(patients: &[HierarchicalPatientData]) -> Self {
        let observations = patients
            .iter()
            .flat_map(|patient| patient.observations.iter().copied())
            .collect::<Vec<_>>();
        let patient_means = patients
            .iter()
            .map(HierarchicalPatientData::observed_mean)
            .collect::<Vec<_>>();
        let (_, patient_mean_sd) = mean_and_sample_sd(patient_means.iter().copied());
        Self {
            global_mean: observations.iter().sum::<f64>() / observations.len() as f64,
            patient_means,
            patient_mean_sd,
        }
    }
}

/// Gaussian observations nested in patients with a shared, known observation SD.
///
/// The likelihood is `y_ij ~ Normal(mu_j, known_sigma)`, with non-centered patient
/// means `mu_j = mu + tau * z_j` and independent `z_j ~ Normal(0, 1)`. Priors are
/// `mu ~ Normal(global_prior_mean, global_prior_sd)` and
/// `tau ~ HalfNormal(between_patient_sd_prior)`. Normal scales are standard
/// deviations; the half-normal argument is the SD of its underlying zero-mean
/// normal distribution. PyMC and NumPyro use this same parameterization.
#[derive(Clone, Debug)]
pub struct GaussianHierarchySpec {
    pub global_prior_mean: f64,
    pub global_prior_sd: f64,
    pub between_patient_sd_prior: f64,
    pub known_sigma: f64,
    pub patients: Vec<HierarchicalPatientData>,
}

impl GaussianHierarchySpec {
    fn validate_and_sort(mut self) -> Result<Self, BayesError> {
        if !self.global_prior_mean.is_finite() {
            return Err(BayesError::InvalidSpec(
                "global prior mean must be finite".into(),
            ));
        }
        for (value, name) in [
            (self.global_prior_sd, "global prior standard deviation"),
            (
                self.between_patient_sd_prior,
                "between-patient standard deviation prior scale",
            ),
            (self.known_sigma, "known observation standard deviation"),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(BayesError::InvalidSpec(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if self.patients.len() < 3 {
            return Err(BayesError::InvalidSpec(
                "hierarchical model requires at least three patients".into(),
            ));
        }
        self.patients
            .sort_by(|left, right| left.patient_id.cmp(&right.patient_id));
        let mut observations = 0_usize;
        for (index, patient) in self.patients.iter().enumerate() {
            require_identifier("hierarchical patient_id", &patient.patient_id)?;
            if index > 0 && self.patients[index - 1].patient_id == patient.patient_id {
                return Err(BayesError::InvalidSpec(format!(
                    "duplicate patient group {}",
                    patient.patient_id
                )));
            }
            if patient.observations.len() < 2 {
                return Err(BayesError::InvalidSpec(format!(
                    "patient {} requires at least two observations",
                    patient.patient_id
                )));
            }
            if patient.observations.iter().any(|value| !value.is_finite()) {
                return Err(BayesError::InvalidSpec(format!(
                    "patient {} has a non-finite observation",
                    patient.patient_id
                )));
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
        Ok(self)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct GaussianHierarchyModelIr {
    pub format: &'static str,
    pub version: u32,
    pub family: &'static str,
    pub global_mean_prior: NormalPrior,
    pub between_patient_sd_prior: HalfNormalPrior,
    pub patient_effect_parameterization: &'static str,
    pub likelihood: KnownSigmaLikelihood,
    pub observation_unit: &'static str,
    pub biological_unit: &'static str,
    pub hierarchy: [&'static str; 1],
    pub spatial_component: &'static str,
    pub generated_quantities: [&'static str; 3],
    pub posterior_predictive_statistics: [&'static str; 2],
    pub backend_capability: BackendCapability,
    pub maturity: ModelMaturity,
}

#[derive(Clone, Debug, Serialize)]
pub struct NormalPrior {
    pub family: &'static str,
    pub mean: f64,
    pub sd: f64,
    pub rationale: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct HalfNormalPrior {
    pub family: &'static str,
    pub sd: f64,
    pub support: &'static str,
    pub rationale: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct KnownSigmaLikelihood {
    pub family: &'static str,
    pub known_sigma: f64,
    pub link: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct GaussianHierarchyWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub model: GaussianHierarchyModelIr,
    pub patients: Vec<HierarchicalPatientData>,
    pub sampling: NutsSamplingSpec,
    pub resources: WorkerResourceLimits,
    pub diagnostic_policy: DiagnosticPolicy,
}

impl GaussianHierarchyWorkerRequest {
    pub fn new(
        spec: GaussianHierarchySpec,
        sampling: NutsSamplingSpec,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        let spec = spec.validate_and_sort()?;
        sampling.validate()?;
        if !is_worker_timeout(timeout_seconds) {
            return Err(BayesError::InvalidSpec(
                "worker timeout must be between 1 and 3600 seconds".into(),
            ));
        }
        let total_iterations = sampling.total_iterations();
        let maximum_total_iterations = 800_000;
        if total_iterations > maximum_total_iterations {
            return Err(BayesError::InvalidSpec(format!(
                "requested {total_iterations} NUTS iterations exceed the {maximum_total_iterations} limit"
            )));
        }
        let maximum_output_bytes = declared_output_bytes(&spec.patients);
        Ok(Self {
            format: WORKER_REQUEST_FORMAT,
            version: WORKER_REQUEST_VERSION,
            backend: pymc_contract(environment_lock_sha256, worker_sha256),
            model: GaussianHierarchyModelIr {
                format: MODEL_FORMAT,
                version: MODEL_VERSION,
                family: "gaussian_patient_varying_intercept",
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
                likelihood: KnownSigmaLikelihood {
                    family: "normal_known_sigma",
                    known_sigma: spec.known_sigma,
                    link: "identity",
                },
                observation_unit: "patient_nested_scalar_observation",
                biological_unit: "patient",
                hierarchy: ["patient"],
                spatial_component: "none",
                generated_quantities: [
                    "patient_mean",
                    "variance_partition",
                    "posterior_predictive_observation",
                ],
                posterior_predictive_statistics: ["global_mean", "patient_mean_sd"],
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
pub struct GaussianHierarchyPosterior {
    pub global_mean: McseScalarSummary,
    pub between_patient_sd: McseScalarSummary,
    pub variance_partition_mean: f64,
}

const POOLING_WARNING: &str = "shrinkage_is_model_dependent_not_a_quality_score";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PartialPoolingSummary {
    pub patient_id: String,
    pub observation_count: usize,
    pub raw_mean: f64,
    pub posterior_mean: f64,
    pub posterior_sd: f64,
    pub interval_lower: f64,
    pub interval_upper: f64,
    pub mcse_mean: f64,
    pub shrinkage: f64,
    pub warning: String,
}

impl PartialPoolingSummary {
    /// The valid row of `patient` that takes the most bytes as JSON.
    pub(crate) fn longest(patient: &HierarchicalPatientData) -> Self {
        let positive = f64::MIN_POSITIVE;
        Self {
            patient_id: patient.patient_id.clone(),
            observation_count: patient.observations.len(),
            raw_mean: -positive,
            posterior_mean: -positive,
            posterior_sd: positive,
            interval_lower: -positive,
            interval_upper: -positive,
            mcse_mean: positive,
            shrinkage: -positive,
            warning: POOLING_WARNING.into(),
        }
    }

    pub fn posterior(&self) -> McseScalarSummary {
        McseScalarSummary {
            mean: self.posterior_mean,
            sd: self.posterior_sd,
            interval_lower: self.interval_lower,
            interval_upper: self.interval_upper,
            mcse_mean: self.mcse_mean,
        }
    }

    pub(crate) fn matches(&self, patient: &HierarchicalPatientData) -> bool {
        self.patient_id == patient.patient_id
            && self.observation_count == patient.observations.len()
            && self.warning == POOLING_WARNING
            && finite(&[
                self.raw_mean,
                self.posterior_mean,
                self.posterior_sd,
                self.mcse_mean,
                self.interval_lower,
                self.interval_upper,
                self.shrinkage,
            ])
            && self.posterior_sd > 0.0
            && self.mcse_mean >= 0.0
            && self.interval_lower <= self.interval_upper
            && !differs_from_observed(self.raw_mean, patient.observed_mean())
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HierarchicalPosteriorPredictive {
    pub observed_global_mean: f64,
    pub replicated_global_mean_mean: f64,
    pub replicated_global_mean_sd: f64,
    pub probability_replicated_global_mean_at_least_observed: f64,
    pub observed_patient_mean_sd: f64,
    pub replicated_patient_mean_sd_mean: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HierarchicalWorkerResult {
    pub(crate) format: String,
    pub(crate) version: u32,
    pub backend: WorkerBackend,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: GaussianHierarchyPosterior,
    pub partial_pooling: Vec<PartialPoolingSummary>,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: HierarchicalPosteriorPredictive,
}

impl HierarchicalWorkerResult {
    pub fn validate(
        &self,
        request: &GaussianHierarchyWorkerRequest,
        expected_request_sha256: &str,
    ) -> Result<(), BayesError> {
        self.validate_for_backend(
            request,
            expected_request_sha256,
            "marklab.pymc_hierarchical_worker_result",
            &request.backend,
        )
    }

    pub(crate) fn validate_for_backend(
        &self,
        request: &GaussianHierarchyWorkerRequest,
        expected_request_sha256: &str,
        expected_format: &str,
        expected_backend: &BackendContract,
    ) -> Result<(), BayesError> {
        if self.fit_state == FitState::ApproximateOnly {
            return Err(BayesError::WorkerContract(
                "hierarchical NUTS cannot return approximate-only state".into(),
            ));
        }
        if self.format != expected_format || self.version != 1 {
            return Err(BayesError::WorkerContract(
                "unsupported hierarchical worker result".into(),
            ));
        }
        if !self.backend.matches(expected_backend) || self.request_sha256 != expected_request_sha256
        {
            return Err(BayesError::WorkerContract(
                "hierarchical backend or request identity mismatch".into(),
            ));
        }
        if !self.sampling.matches(&request.sampling) {
            return Err(BayesError::WorkerContract(
                "hierarchical sampling counts mismatch".into(),
            ));
        }
        if self.partial_pooling.len() != request.patients.len() {
            return Err(BayesError::WorkerContract(
                "partial-pooling patient count mismatch".into(),
            ));
        }
        validate_scalar(&self.posterior.global_mean, SummarySupport::Real)?;
        validate_scalar(&self.posterior.between_patient_sd, SummarySupport::Positive)?;
        if !(0.0..=1.0).contains(&self.posterior.variance_partition_mean) {
            return Err(BayesError::WorkerContract(
                "invalid hierarchical variance summary".into(),
            ));
        }
        for (summary, patient) in self.partial_pooling.iter().zip(&request.patients) {
            if !summary.matches(patient) {
                return Err(BayesError::WorkerContract(
                    "invalid partial-pooling summary".into(),
                ));
            }
        }
        if !finite(&[
            self.posterior_predictive.observed_global_mean,
            self.posterior_predictive.replicated_global_mean_mean,
            self.posterior_predictive.replicated_global_mean_sd,
            self.posterior_predictive
                .probability_replicated_global_mean_at_least_observed,
            self.posterior_predictive.observed_patient_mean_sd,
            self.posterior_predictive.replicated_patient_mean_sd_mean,
        ]) || self.posterior_predictive.replicated_global_mean_sd < 0.0
            || self.posterior_predictive.observed_patient_mean_sd < 0.0
            || self.posterior_predictive.replicated_patient_mean_sd_mean < 0.0
            || !diagnostics_in_range(&self.diagnostics)
            || !(0.0..=1.0).contains(
                &self
                    .posterior_predictive
                    .probability_replicated_global_mean_at_least_observed,
            )
        {
            return Err(BayesError::WorkerContract(
                "invalid hierarchical diagnostics or predictive result".into(),
            ));
        }
        let observed = ObservedPatientMeans::new(&request.patients);
        if differs_from_observed(
            self.posterior_predictive.observed_global_mean,
            observed.global_mean,
        ) || differs_from_observed(
            self.posterior_predictive.observed_patient_mean_sd,
            observed.patient_mean_sd,
        ) {
            return Err(BayesError::WorkerContract(
                "hierarchical posterior predictive changed observed summaries".into(),
            ));
        }
        validate_fit_state(
            self.fit_state,
            &self.diagnostics,
            &request.diagnostic_policy,
            "hierarchical fit state disagrees with diagnostics",
        )
    }

    pub fn into_fit(
        self,
        request: GaussianHierarchyWorkerRequest,
        input: GaussianHierarchyInputIdentity,
    ) -> GaussianHierarchyFit {
        GaussianHierarchyFit {
            format: "marklab.bayesian_hierarchical_fit",
            version: 1,
            backend: self.backend,
            model: request.model,
            input,
            fit_state: self.fit_state,
            claim_status: experimental_claim(self.fit_state),
            sampling: self.sampling,
            posterior: self.posterior,
            partial_pooling: self.partial_pooling,
            diagnostics: self.diagnostics,
            posterior_predictive: self.posterior_predictive,
            seed: request.sampling.seed,
            request_sha256: self.request_sha256,
        }
    }
}

fn validate_scalar(summary: &McseScalarSummary, support: SummarySupport) -> Result<(), BayesError> {
    validate_mcse_summary(summary, support, "invalid scalar posterior summary")
}

#[derive(Clone, Debug, Serialize)]
pub struct GaussianHierarchyInputIdentity {
    pub path: String,
    pub patients: usize,
    pub observations: usize,
    pub patient_data_sha256: String,
}

#[derive(Debug, Serialize)]
pub struct GaussianHierarchyFit {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub model: GaussianHierarchyModelIr,
    pub input: GaussianHierarchyInputIdentity,
    pub fit_state: FitState,
    pub claim_status: ClaimStatus,
    pub sampling: SamplingSummary,
    pub posterior: GaussianHierarchyPosterior,
    pub partial_pooling: Vec<PartialPoolingSummary>,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: HierarchicalPosteriorPredictive,
    pub seed: u64,
    pub request_sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampling() -> NutsSamplingSpec {
        NutsSamplingSpec {
            chains: 2,
            tune_per_chain: 500,
            draws_per_chain: 1_000,
            target_accept: 0.9,
            seed: 5,
        }
    }

    #[test]
    fn hierarchy_request_canonicalizes_patient_order() {
        let request = GaussianHierarchyWorkerRequest::new(
            GaussianHierarchySpec {
                global_prior_mean: 0.0,
                global_prior_sd: 5.0,
                between_patient_sd_prior: 2.0,
                known_sigma: 1.0,
                patients: vec![
                    patient("p-3", &[3.0, 4.0]),
                    patient("p-1", &[1.0, 2.0]),
                    patient("p-2", &[2.0, 3.0]),
                ],
            },
            sampling(),
            "lock".into(),
            "worker".into(),
            180,
        )
        .expect("request");
        assert_eq!(request.patients[0].patient_id, "p-1");
        assert_eq!(request.patients[2].patient_id, "p-3");
        assert_eq!(request.observation_count(), 6);
        assert_eq!(request.model.patient_effect_parameterization, "noncentered");
    }

    #[test]
    fn hierarchy_request_rejects_patient_without_replication() {
        let result = GaussianHierarchyWorkerRequest::new(
            GaussianHierarchySpec {
                global_prior_mean: 0.0,
                global_prior_sd: 5.0,
                between_patient_sd_prior: 2.0,
                known_sigma: 1.0,
                patients: vec![
                    patient("p-1", &[1.0]),
                    patient("p-2", &[2.0, 3.0]),
                    patient("p-3", &[3.0, 4.0]),
                ],
            },
            sampling(),
            "lock".into(),
            "worker".into(),
            180,
        );
        assert!(matches!(result, Err(BayesError::InvalidSpec(_))));
    }

    #[test]
    fn hierarchy_request_applies_the_identifier_rule_to_patient_ids() {
        let request = |first: &str| {
            GaussianHierarchyWorkerRequest::new(
                GaussianHierarchySpec {
                    global_prior_mean: 0.0,
                    global_prior_sd: 5.0,
                    between_patient_sd_prior: 2.0,
                    known_sigma: 1.0,
                    patients: vec![
                        patient(first, &[1.0, 2.0]),
                        patient("p-2", &[2.0, 3.0]),
                        patient("p-3", &[3.0, 4.0]),
                    ],
                },
                sampling(),
                "lock".into(),
                "worker".into(),
                180,
            )
        };
        assert!(request(&"p".repeat(255)).is_ok());
        for invalid in [" p-1".to_owned(), "p\u{7}1".to_owned(), "p".repeat(256)] {
            match request(&invalid) {
                Err(BayesError::InvalidSpec(message)) => assert_eq!(
                    message,
                    format!("hierarchical patient_id {}", marklab_core::IDENTIFIER_RULE)
                ),
                other => panic!("{invalid:?}: {other:?}"),
            }
        }
    }

    fn patient(patient_id: &str, observations: &[f64]) -> HierarchicalPatientData {
        HierarchicalPatientData {
            patient_id: patient_id.into(),
            observations: observations.to_vec(),
        }
    }
}
