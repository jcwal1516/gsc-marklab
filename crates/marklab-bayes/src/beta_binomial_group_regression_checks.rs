use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{
    CheckedModel, Parameter, PatientEffect, SensitivityKind, POSITIVE, PROBABILITY, UNIT,
};
use crate::{
    BetaBinomialGroupPatientPosterior, BetaBinomialGroupPosteriorPredictive,
    BetaBinomialGroupRegressionInputIdentity, BetaBinomialGroupRegressionModelIr,
    BetaBinomialGroupRegressionPosterior, BetaBinomialGroupRegressionWorkerRequest,
    BetaBinomialGroupRegressionWorkerResult, PosteriorDiagnostics,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_beta_binomial_group_regression_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_beta_binomial_group_regression_worker_result";

refit_request! {
    request: NumpyroBetaBinomialGroupRegressionWorkerRequest,
    source: BetaBinomialGroupRegressionWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro beta-binomial group identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroBetaBinomialGroupRegressionWorkerResult,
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

pub struct BetaBinomialGroupRegression;

impl CheckedModel for BetaBinomialGroupRegression {
    const LABEL: &'static str = "beta-binomial group";
    const AGREEMENT_FORMAT: &'static str =
        "marklab.bayesian_beta_binomial_group_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str =
        "marklab.bayesian_beta_binomial_group_regression_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::Prior;
    const TOLERANCES: &'static [(&'static str, std::ops::RangeInclusive<f64>)] = &[
        ("minimum_probability_tolerance", PROBABILITY),
        ("minimum_log_odds_tolerance", UNIT),
        ("minimum_concentration_tolerance", POSITIVE),
        ("minimum_patient_tolerance", PROBABILITY),
    ];
    const PRIOR_SCALES: &'static [&'static str] = &[
        "intercept_prior_sd",
        "group_effect_prior_sd",
        "concentration_prior_sd",
    ];
    const PATIENT_EFFECTS: &'static [PatientEffect<Self::Patient>] = &[PatientEffect {
        name: "patient_probabilities",
        shift_name: Some("patient_probability_rms_standardized_shift"),
        tolerance: 3,
        summary: |patient| patient.posterior_probability,
    }];

    type Request = BetaBinomialGroupRegressionWorkerRequest;
    type ModelIr = BetaBinomialGroupRegressionModelIr;
    type Input = BetaBinomialGroupRegressionInputIdentity;
    type Fit = BetaBinomialGroupRegressionWorkerResult;
    type Patient = BetaBinomialGroupPatientPosterior;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64) {
        (request.model, request.sampling.seed)
    }

    fn parameters(fit: &Self::Fit) -> Vec<Parameter> {
        let posterior = &fit.posterior;
        Parameter::table([
            (
                "intercept_log_odds",
                "intercept_standardized_shift",
                1,
                posterior.intercept_log_odds,
            ),
            (
                "group_log_odds_effect",
                "group_effect_standardized_shift",
                1,
                posterior.group_log_odds_effect,
            ),
            (
                "reference_probability",
                "reference_probability_standardized_shift",
                0,
                posterior.reference_probability,
            ),
            (
                "comparison_probability",
                "comparison_probability_standardized_shift",
                0,
                posterior.comparison_probability,
            ),
            (
                "probability_difference",
                "probability_difference_standardized_shift",
                0,
                posterior.probability_difference_comparison_minus_reference,
            ),
            (
                "odds_ratio",
                "odds_ratio_standardized_shift",
                1,
                posterior.odds_ratio,
            ),
            (
                "concentration",
                "concentration_standardized_shift",
                2,
                posterior.concentration,
            ),
        ])
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.patients
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.patient_id == right.patient_id
            && left.group == right.group
            && left.successes == right.successes
            && left.trials == right.trials
    }
}
