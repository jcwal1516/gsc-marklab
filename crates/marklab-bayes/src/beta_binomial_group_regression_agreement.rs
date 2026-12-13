use serde::{Deserialize, Serialize};

use crate::agreement_metric::AgreementVerdict;
use crate::agreement_metric::{
    compare_parameter, MatchedPatients, ParameterAgreement, PatientAgreement,
};
use crate::agreement_refit::{refit_payload, refit_request};
use crate::AgreementStatus;
use crate::ClaimStatus;
use crate::{
    BayesError, BetaBinomialGroupPatientPosterior, BetaBinomialGroupPosteriorPredictive,
    BetaBinomialGroupRegressionInputIdentity, BetaBinomialGroupRegressionModelIr,
    BetaBinomialGroupRegressionPosterior, BetaBinomialGroupRegressionWorkerRequest,
    BetaBinomialGroupRegressionWorkerResult, FitState, McseScalarSummary, PosteriorDiagnostics,
    SamplingSummary, WorkerBackend,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_beta_binomial_group_regression_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_beta_binomial_group_regression_worker_result";

refit_request! {
    request: NumpyroBetaBinomialGroupRegressionWorkerRequest,
    source: BetaBinomialGroupRegressionWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro beta-binomial group identities must be SHA-256 digests",
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroBetaBinomialGroupRegressionWorkerResult {
    format: String,
    version: u32,
    backend: WorkerBackend,
    jax_version: String,
    request_sha256: String,
    source_request_sha256: String,
    fit_state: FitState,
    sampling: SamplingSummary,
    posterior: BetaBinomialGroupRegressionPosterior,
    patients: Vec<BetaBinomialGroupPatientPosterior>,
    diagnostics: PosteriorDiagnostics,
    posterior_predictive: BetaBinomialGroupPosteriorPredictive,
}

refit_payload! {
    reply: NumpyroBetaBinomialGroupRegressionWorkerResult,
    request: NumpyroBetaBinomialGroupRegressionWorkerRequest,
    fit: BetaBinomialGroupRegressionWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro beta-binomial group result identity mismatch",
    summary: BetaBinomialGroupBackendSummary {
        posterior: BetaBinomialGroupRegressionPosterior,
        patients: Vec<BetaBinomialGroupPatientPosterior>,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: BetaBinomialGroupPosteriorPredictive,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BetaBinomialGroupAgreementPolicy {
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_log_odds_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
    pub minimum_patient_tolerance: f64,
}

impl BetaBinomialGroupAgreementPolicy {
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
                "beta-binomial group agreement controls are invalid".into(),
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialGroupAgreementComparison {
    pub intercept_log_odds: ParameterAgreement,
    pub group_log_odds_effect: ParameterAgreement,
    pub reference_probability: ParameterAgreement,
    pub comparison_probability: ParameterAgreement,
    pub probability_difference: ParameterAgreement,
    pub odds_ratio: ParameterAgreement,
    pub concentration: ParameterAgreement,
    pub patient_probabilities: PatientAgreement,
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_log_odds_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
    pub minimum_patient_tolerance: f64,
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialGroupAgreementResult {
    pub format: &'static str,
    pub version: u32,
    pub model: BetaBinomialGroupRegressionModelIr,
    pub input: BetaBinomialGroupRegressionInputIdentity,
    pub fit_state: FitState,
    pub agreement_status: AgreementStatus,
    pub pymc: BetaBinomialGroupBackendSummary,
    pub numpyro: BetaBinomialGroupBackendSummary,
    pub comparison: BetaBinomialGroupAgreementComparison,
    pub seed: u64,
    pub claim_status: ClaimStatus,
}

impl BetaBinomialGroupAgreementResult {
    pub fn new(
        source_request: BetaBinomialGroupRegressionWorkerRequest,
        input: BetaBinomialGroupRegressionInputIdentity,
        pymc: BetaBinomialGroupRegressionWorkerResult,
        numpyro: BetaBinomialGroupRegressionWorkerResult,
        policy: BetaBinomialGroupAgreementPolicy,
    ) -> Result<Self, BayesError> {
        let policy = policy.validate()?;
        let patients = MatchedPatients::new(
            "beta-binomial group",
            &pymc.patients,
            &numpyro.patients,
            policy.maximum_standardized_difference,
            |left, right| {
                left.patient_id == right.patient_id
                    && left.group == right.group
                    && left.successes == right.successes
                    && left.trials == right.trials
            },
        )?;
        let probability = |left: &McseScalarSummary, right: &McseScalarSummary| {
            compare_parameter(
                left,
                right,
                policy.maximum_standardized_difference,
                policy.minimum_probability_tolerance,
            )
        };
        let log_odds = |left: &McseScalarSummary, right: &McseScalarSummary| {
            compare_parameter(
                left,
                right,
                policy.maximum_standardized_difference,
                policy.minimum_log_odds_tolerance,
            )
        };
        let intercept_log_odds = log_odds(
            &pymc.posterior.intercept_log_odds,
            &numpyro.posterior.intercept_log_odds,
        );
        let group_log_odds_effect = log_odds(
            &pymc.posterior.group_log_odds_effect,
            &numpyro.posterior.group_log_odds_effect,
        );
        let reference_probability = probability(
            &pymc.posterior.reference_probability,
            &numpyro.posterior.reference_probability,
        );
        let comparison_probability = probability(
            &pymc.posterior.comparison_probability,
            &numpyro.posterior.comparison_probability,
        );
        let probability_difference = probability(
            &pymc
                .posterior
                .probability_difference_comparison_minus_reference,
            &numpyro
                .posterior
                .probability_difference_comparison_minus_reference,
        );
        let odds_ratio = log_odds(&pymc.posterior.odds_ratio, &numpyro.posterior.odds_ratio);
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
        let agrees = [
            &intercept_log_odds,
            &group_log_odds_effect,
            &reference_probability,
            &comparison_probability,
            &probability_difference,
            &odds_ratio,
            &concentration,
        ]
        .iter()
        .all(|comparison| comparison.passes)
            && patient_probabilities.agreement.passes;
        let verdict = AgreementVerdict::new(pymc.fit_state, numpyro.fit_state, agrees);
        let seed = source_request.sampling.seed;
        Ok(Self {
            format: "marklab.bayesian_beta_binomial_group_cross_backend_agreement",
            version: 1,
            model: source_request.model,
            input,
            fit_state: verdict.fit_state,
            agreement_status: verdict.agreement_status,
            pymc: BetaBinomialGroupBackendSummary::from_fit(pymc),
            numpyro: BetaBinomialGroupBackendSummary::from_fit(numpyro),
            comparison: BetaBinomialGroupAgreementComparison {
                intercept_log_odds,
                group_log_odds_effect,
                reference_probability,
                comparison_probability,
                probability_difference,
                odds_ratio,
                concentration,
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
