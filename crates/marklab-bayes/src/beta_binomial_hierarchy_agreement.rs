use serde::{Deserialize, Serialize};

use crate::agreement_metric::AgreementVerdict;
use crate::agreement_metric::{
    compare_parameter, MatchedPatients, ParameterAgreement, PatientAgreement,
};
use crate::agreement_refit::{refit_payload, refit_request};
use crate::AgreementStatus;
use crate::ClaimStatus;
use crate::{
    BayesError, BetaBinomialHierarchyInputIdentity, BetaBinomialHierarchyModelIr,
    BetaBinomialHierarchyPosterior, BetaBinomialHierarchyWorkerRequest,
    BetaBinomialHierarchyWorkerResult, BetaBinomialPatientPosterior,
    BetaBinomialPosteriorPredictive, FitState, PosteriorDiagnostics, SamplingSummary,
    WorkerBackend,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_beta_binomial_hierarchy_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_beta_binomial_hierarchy_worker_result";

refit_request! {
    request: NumpyroBetaBinomialHierarchyWorkerRequest,
    source: BetaBinomialHierarchyWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro beta-binomial identities must be SHA-256 digests",
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroBetaBinomialHierarchyWorkerResult {
    format: String,
    version: u32,
    backend: WorkerBackend,
    jax_version: String,
    request_sha256: String,
    source_request_sha256: String,
    fit_state: FitState,
    sampling: SamplingSummary,
    posterior: BetaBinomialHierarchyPosterior,
    patients: Vec<BetaBinomialPatientPosterior>,
    diagnostics: PosteriorDiagnostics,
    posterior_predictive: BetaBinomialPosteriorPredictive,
}

refit_payload! {
    reply: NumpyroBetaBinomialHierarchyWorkerResult,
    request: NumpyroBetaBinomialHierarchyWorkerRequest,
    fit: BetaBinomialHierarchyWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro beta-binomial result identity mismatch",
    summary: BetaBinomialBackendSummary {
        posterior: BetaBinomialHierarchyPosterior,
        patients: Vec<BetaBinomialPatientPosterior>,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: BetaBinomialPosteriorPredictive,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BetaBinomialAgreementPolicy {
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
    pub minimum_patient_tolerance: f64,
}

impl BetaBinomialAgreementPolicy {
    fn validate(self) -> Result<Self, BayesError> {
        if !self.maximum_standardized_difference.is_finite()
            || !(1.0..=10.0).contains(&self.maximum_standardized_difference)
            || !self.minimum_probability_tolerance.is_finite()
            || !(0.0..=0.25).contains(&self.minimum_probability_tolerance)
            || !self.minimum_concentration_tolerance.is_finite()
            || self.minimum_concentration_tolerance <= 0.0
            || !self.minimum_patient_tolerance.is_finite()
            || !(0.0..=0.25).contains(&self.minimum_patient_tolerance)
        {
            return Err(BayesError::InvalidSpec(
                "beta-binomial agreement controls are invalid".into(),
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialAgreementComparison {
    pub population_probability: ParameterAgreement,
    pub concentration: ParameterAgreement,
    pub patient_probabilities: PatientAgreement,
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
    pub minimum_patient_tolerance: f64,
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialAgreementResult {
    pub format: &'static str,
    pub version: u32,
    pub model: BetaBinomialHierarchyModelIr,
    pub input: BetaBinomialHierarchyInputIdentity,
    pub fit_state: FitState,
    pub agreement_status: AgreementStatus,
    pub pymc: BetaBinomialBackendSummary,
    pub numpyro: BetaBinomialBackendSummary,
    pub comparison: BetaBinomialAgreementComparison,
    pub seed: u64,
    pub claim_status: ClaimStatus,
}

impl BetaBinomialAgreementResult {
    pub fn new(
        source_request: BetaBinomialHierarchyWorkerRequest,
        input: BetaBinomialHierarchyInputIdentity,
        pymc: BetaBinomialHierarchyWorkerResult,
        numpyro: BetaBinomialHierarchyWorkerResult,
        policy: BetaBinomialAgreementPolicy,
    ) -> Result<Self, BayesError> {
        let policy = policy.validate()?;
        let patients = MatchedPatients::new(
            "beta-binomial",
            &pymc.patients,
            &numpyro.patients,
            policy.maximum_standardized_difference,
            |left, right| {
                left.patient_id == right.patient_id
                    && left.successes == right.successes
                    && left.trials == right.trials
            },
        )?;
        let population_probability = compare_parameter(
            &pymc.posterior.population_probability,
            &numpyro.posterior.population_probability,
            policy.maximum_standardized_difference,
            policy.minimum_probability_tolerance,
        );
        let concentration = compare_parameter(
            &pymc.posterior.concentration,
            &numpyro.posterior.concentration,
            policy.maximum_standardized_difference,
            policy.minimum_concentration_tolerance,
        );
        let patient_probabilities = patients.compare(
            |patient| patient.posterior_probability,
            policy.minimum_patient_tolerance,
        );
        let agrees = population_probability.passes
            && concentration.passes
            && patient_probabilities.agreement.passes;
        let verdict = AgreementVerdict::new(pymc.fit_state, numpyro.fit_state, agrees);
        let seed = source_request.sampling.seed;
        Ok(Self {
            format: "marklab.bayesian_beta_binomial_cross_backend_agreement",
            version: 1,
            model: source_request.model,
            input,
            fit_state: verdict.fit_state,
            agreement_status: verdict.agreement_status,
            pymc: BetaBinomialBackendSummary::from_fit(pymc),
            numpyro: BetaBinomialBackendSummary::from_fit(numpyro),
            comparison: BetaBinomialAgreementComparison {
                population_probability,
                concentration,
                patient_probabilities,
                maximum_standardized_difference: policy.maximum_standardized_difference,
                minimum_probability_tolerance: policy.minimum_probability_tolerance,
                minimum_concentration_tolerance: policy.minimum_concentration_tolerance,
                minimum_patient_tolerance: policy.minimum_patient_tolerance,
            },
            seed,
            claim_status: verdict.claim_status,
        })
    }
}
