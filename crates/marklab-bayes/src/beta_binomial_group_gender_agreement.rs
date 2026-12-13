use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::agreement_metric::AgreementVerdict;
use crate::agreement_metric::{
    compare_parameter, MatchedPatients, ParameterAgreement, PatientAgreement,
};
use crate::agreement_refit::{refit_payload, refit_request};
use crate::AgreementStatus;
use crate::ClaimStatus;
use crate::{
    BayesError, BetaBinomialGroupGenderPatientPosterior,
    BetaBinomialGroupGenderPosteriorPredictive, BetaBinomialGroupGenderRegressionInputIdentity,
    BetaBinomialGroupGenderRegressionModelIr, BetaBinomialGroupGenderRegressionPosterior,
    BetaBinomialGroupGenderRegressionWorkerRequest, BetaBinomialGroupGenderRegressionWorkerResult,
    FitState, PosteriorDiagnostics, SamplingSummary, WorkerBackend,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_beta_binomial_group_gender_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_beta_binomial_group_gender_worker_result";

refit_request! {
    request: NumpyroBetaBinomialGroupGenderWorkerRequest,
    source: BetaBinomialGroupGenderRegressionWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro group/gender identities must be SHA-256 digests",
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroBetaBinomialGroupGenderWorkerResult {
    format: String,
    version: u32,
    backend: WorkerBackend,
    jax_version: String,
    request_sha256: String,
    source_request_sha256: String,
    fit_state: FitState,
    sampling: SamplingSummary,
    posterior: BetaBinomialGroupGenderRegressionPosterior,
    patients: Vec<BetaBinomialGroupGenderPatientPosterior>,
    diagnostics: PosteriorDiagnostics,
    posterior_predictive: BetaBinomialGroupGenderPosteriorPredictive,
}

refit_payload! {
    reply: NumpyroBetaBinomialGroupGenderWorkerResult,
    request: NumpyroBetaBinomialGroupGenderWorkerRequest,
    fit: BetaBinomialGroupGenderRegressionWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro group/gender result identity mismatch",
    summary: BetaBinomialGroupGenderBackendSummary {
        posterior: BetaBinomialGroupGenderRegressionPosterior,
        patients: Vec<BetaBinomialGroupGenderPatientPosterior>,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: BetaBinomialGroupGenderPosteriorPredictive,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BetaBinomialGroupGenderAgreementPolicy {
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_log_odds_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
    pub minimum_patient_tolerance: f64,
}

impl BetaBinomialGroupGenderAgreementPolicy {
    fn validate(self) -> Result<Self, BayesError> {
        if !self.maximum_standardized_difference.is_finite()
            || !(1.0..=10.0).contains(&self.maximum_standardized_difference)
            || !self.minimum_probability_tolerance.is_finite()
            || !(0.0..=0.25).contains(&self.minimum_probability_tolerance)
            || !self.minimum_log_odds_tolerance.is_finite()
            || !(0.0..=1.0).contains(&self.minimum_log_odds_tolerance)
            || !self.minimum_concentration_tolerance.is_finite()
            || self.minimum_concentration_tolerance <= 0.0
            || !self.minimum_patient_tolerance.is_finite()
            || !(0.0..=0.25).contains(&self.minimum_patient_tolerance)
        {
            return Err(BayesError::InvalidSpec(
                "group/gender agreement controls are invalid".into(),
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialGroupGenderAgreementComparison {
    pub parameters: BTreeMap<String, ParameterAgreement>,
    pub patient_probabilities: PatientAgreement,
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_log_odds_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
    pub minimum_patient_tolerance: f64,
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialGroupGenderAgreementResult {
    pub format: &'static str,
    pub version: u32,
    pub model: BetaBinomialGroupGenderRegressionModelIr,
    pub input: BetaBinomialGroupGenderRegressionInputIdentity,
    pub fit_state: FitState,
    pub agreement_status: AgreementStatus,
    pub pymc: BetaBinomialGroupGenderBackendSummary,
    pub numpyro: BetaBinomialGroupGenderBackendSummary,
    pub comparison: BetaBinomialGroupGenderAgreementComparison,
    pub seed: u64,
    pub claim_status: ClaimStatus,
}

impl BetaBinomialGroupGenderAgreementResult {
    pub fn new(
        source_request: BetaBinomialGroupGenderRegressionWorkerRequest,
        input: BetaBinomialGroupGenderRegressionInputIdentity,
        pymc: BetaBinomialGroupGenderRegressionWorkerResult,
        numpyro: BetaBinomialGroupGenderRegressionWorkerResult,
        policy: BetaBinomialGroupGenderAgreementPolicy,
    ) -> Result<Self, BayesError> {
        let policy = policy.validate()?;
        let patients = MatchedPatients::new(
            "group/gender",
            &pymc.patients,
            &numpyro.patients,
            policy.maximum_standardized_difference,
            |left, right| {
                left.patient_id == right.patient_id
                    && left.group == right.group
                    && left.gender == right.gender
                    && left.successes == right.successes
                    && left.trials == right.trials
            },
        )?;
        let p = &pymc.posterior;
        let n = &numpyro.posterior;
        let mut parameters = BTreeMap::new();
        for (name, left, right, tolerance) in [
            (
                "intercept_log_odds",
                &p.intercept_log_odds,
                &n.intercept_log_odds,
                policy.minimum_log_odds_tolerance,
            ),
            (
                "group_log_odds_effect",
                &p.group_log_odds_effect,
                &n.group_log_odds_effect,
                policy.minimum_log_odds_tolerance,
            ),
            (
                "gender_log_odds_effect",
                &p.gender_log_odds_effect,
                &n.gender_log_odds_effect,
                policy.minimum_log_odds_tolerance,
            ),
            (
                "reference_group_reference_gender_probability",
                &p.reference_group_reference_gender_probability,
                &n.reference_group_reference_gender_probability,
                policy.minimum_probability_tolerance,
            ),
            (
                "comparison_group_reference_gender_probability",
                &p.comparison_group_reference_gender_probability,
                &n.comparison_group_reference_gender_probability,
                policy.minimum_probability_tolerance,
            ),
            (
                "reference_group_comparison_gender_probability",
                &p.reference_group_comparison_gender_probability,
                &n.reference_group_comparison_gender_probability,
                policy.minimum_probability_tolerance,
            ),
            (
                "comparison_group_comparison_gender_probability",
                &p.comparison_group_comparison_gender_probability,
                &n.comparison_group_comparison_gender_probability,
                policy.minimum_probability_tolerance,
            ),
            (
                "reference_gender_probability_difference",
                &p.reference_gender_probability_difference,
                &n.reference_gender_probability_difference,
                policy.minimum_probability_tolerance,
            ),
            (
                "comparison_gender_probability_difference",
                &p.comparison_gender_probability_difference,
                &n.comparison_gender_probability_difference,
                policy.minimum_probability_tolerance,
            ),
            (
                "marginal_reference_group_probability",
                &p.marginal_reference_group_probability,
                &n.marginal_reference_group_probability,
                policy.minimum_probability_tolerance,
            ),
            (
                "marginal_comparison_group_probability",
                &p.marginal_comparison_group_probability,
                &n.marginal_comparison_group_probability,
                policy.minimum_probability_tolerance,
            ),
            (
                "marginal_probability_difference_comparison_minus_reference",
                &p.marginal_probability_difference_comparison_minus_reference,
                &n.marginal_probability_difference_comparison_minus_reference,
                policy.minimum_probability_tolerance,
            ),
            (
                "group_odds_ratio",
                &p.group_odds_ratio,
                &n.group_odds_ratio,
                policy.minimum_log_odds_tolerance,
            ),
            (
                "gender_odds_ratio",
                &p.gender_odds_ratio,
                &n.gender_odds_ratio,
                policy.minimum_log_odds_tolerance,
            ),
            (
                "concentration",
                &p.concentration,
                &n.concentration,
                policy.minimum_concentration_tolerance,
            ),
        ] {
            parameters.insert(
                name.into(),
                compare_parameter(
                    left,
                    right,
                    policy.maximum_standardized_difference,
                    tolerance,
                ),
            );
        }
        let patient_probabilities = patients.compare(
            |patient| patient.posterior_probability,
            policy.minimum_patient_tolerance,
        );
        let agrees =
            parameters.values().all(|value| value.passes) && patient_probabilities.agreement.passes;
        let verdict = AgreementVerdict::new(pymc.fit_state, numpyro.fit_state, agrees);
        let seed = source_request.sampling.seed;
        Ok(Self {
            format: "marklab.bayesian_beta_binomial_group_gender_cross_backend_agreement",
            version: 1,
            model: source_request.model,
            input,
            fit_state: verdict.fit_state,
            agreement_status: verdict.agreement_status,
            pymc: BetaBinomialGroupGenderBackendSummary::from_fit(pymc),
            numpyro: BetaBinomialGroupGenderBackendSummary::from_fit(numpyro),
            comparison: BetaBinomialGroupGenderAgreementComparison {
                parameters,
                patient_probabilities,
                maximum_standardized_difference: policy.maximum_standardized_difference,
                minimum_probability_tolerance: policy.minimum_probability_tolerance,
                minimum_log_odds_tolerance: policy.minimum_log_odds_tolerance,
                minimum_concentration_tolerance: policy.minimum_concentration_tolerance,
                minimum_patient_tolerance: policy.minimum_patient_tolerance,
            },
            seed,
            claim_status: verdict.claim_status,
        })
    }
}
