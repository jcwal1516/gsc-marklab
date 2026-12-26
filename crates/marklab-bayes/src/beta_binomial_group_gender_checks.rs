use std::ops::RangeInclusive;

use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{
    parameters_by_field, CheckedModel, Parameter, PatientEffect, SensitivityKind, POSITIVE,
    PROBABILITY, UNIT,
};
use crate::{
    BetaBinomialGroupGenderPatientPosterior, BetaBinomialGroupGenderPosteriorPredictive,
    BetaBinomialGroupGenderRegressionInputIdentity, BetaBinomialGroupGenderRegressionModelIr,
    BetaBinomialGroupGenderRegressionPosterior, BetaBinomialGroupGenderRegressionWorkerRequest,
    BetaBinomialGroupGenderRegressionWorkerResult, PosteriorDiagnostics,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_beta_binomial_group_gender_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_beta_binomial_group_gender_worker_result";

refit_request! {
    request: NumpyroBetaBinomialGroupGenderWorkerRequest,
    source: BetaBinomialGroupGenderRegressionWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro group/gender identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroBetaBinomialGroupGenderWorkerResult,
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

pub struct BetaBinomialGroupGender;

impl CheckedModel for BetaBinomialGroupGender {
    const LABEL: &'static str = "group/gender";
    const AGREEMENT_FORMAT: &'static str =
        "marklab.bayesian_beta_binomial_group_gender_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str =
        "marklab.bayesian_beta_binomial_group_gender_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::Prior;
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)] = &[
        ("minimum_probability_tolerance", PROBABILITY),
        ("minimum_log_odds_tolerance", UNIT),
        ("minimum_concentration_tolerance", POSITIVE),
        ("minimum_patient_tolerance", PROBABILITY),
    ];
    const PRIOR_SCALES: &'static [&'static str] = &[
        "intercept_prior_sd",
        "group_effect_prior_sd",
        "gender_effect_prior_sd",
        "concentration_prior_sd",
    ];
    const NEST_PARAMETERS: bool = true;
    const PATIENT_EFFECTS: &'static [PatientEffect<Self::Patient>] = &[PatientEffect {
        name: "patient_probabilities",
        shift_name: Some("patient_probability_rms_standardized_shift"),
        tolerance: 3,
        summary: |unit| unit.posterior_probability,
    }];

    type Request = BetaBinomialGroupGenderRegressionWorkerRequest;
    type ModelIr = BetaBinomialGroupGenderRegressionModelIr;
    type Input = BetaBinomialGroupGenderRegressionInputIdentity;
    type Fit = BetaBinomialGroupGenderRegressionWorkerResult;
    type Patient = BetaBinomialGroupGenderPatientPosterior;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64) {
        (request.model, request.sampling.seed)
    }

    fn parameters(fit: &Self::Fit) -> Vec<Parameter> {
        let posterior = &fit.posterior;
        parameters_by_field!(posterior;
            0: [reference_group_reference_gender_probability, comparison_group_reference_gender_probability, reference_group_comparison_gender_probability, comparison_group_comparison_gender_probability, reference_gender_probability_difference, comparison_gender_probability_difference, marginal_reference_group_probability, marginal_comparison_group_probability, marginal_probability_difference_comparison_minus_reference],
            1: [intercept_log_odds, group_log_odds_effect, gender_log_odds_effect, group_odds_ratio, gender_odds_ratio],
            2: [concentration],
        )
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.patients
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.patient_id == right.patient_id
            && left.group == right.group
            && left.gender == right.gender
            && left.successes == right.successes
            && left.trials == right.trials
    }
}
