use std::ops::RangeInclusive;

use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{
    parameters_by_field, CheckedModel, Parameter, PatientEffect, SensitivityKind, PROBABILITY, UNIT,
};
use crate::{
    BetaBinomialGroupGenderSlideHierarchyInputIdentity,
    BetaBinomialGroupGenderSlideHierarchyModelIr, BetaBinomialGroupGenderSlideHierarchyPosterior,
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    BetaBinomialGroupGenderSlideHierarchyWorkerResult,
    BetaBinomialGroupGenderSlidePatientPosterior, BetaBinomialGroupGenderSlidePosterior,
    BetaBinomialGroupGenderSlidePosteriorPredictive, PosteriorDiagnostics,
};

const REQUEST_FORMAT: &str =
    "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_worker_request";
const RESULT_FORMAT: &str =
    "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_worker_result";

refit_request! {
    request: NumpyroBetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    source: BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro slide hierarchy identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroBetaBinomialGroupGenderSlideHierarchyWorkerResult,
    request: NumpyroBetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    fit: BetaBinomialGroupGenderSlideHierarchyWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro slide hierarchy result identity mismatch",
    summary: BetaBinomialGroupGenderSlideBackendSummary {
        posterior: BetaBinomialGroupGenderSlideHierarchyPosterior,
        patients: Vec<BetaBinomialGroupGenderSlidePatientPosterior>,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: BetaBinomialGroupGenderSlidePosteriorPredictive,
    }
    worker_only: { slides: Vec<BetaBinomialGroupGenderSlidePosterior>, }
}

pub struct BetaBinomialGroupGenderSlide;

impl CheckedModel for BetaBinomialGroupGenderSlide {
    const LABEL: &'static str = "slide hierarchy";
    const AGREEMENT_FORMAT: &'static str =
        "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str =
        "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::Prior;
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)] = &[
        ("minimum_probability_tolerance", PROBABILITY),
        ("minimum_log_odds_tolerance", UNIT),
        ("minimum_patient_sd_tolerance", UNIT),
        ("minimum_concentration_tolerance", 0.0..=10.0),
        ("minimum_patient_probability_tolerance", PROBABILITY),
        ("minimum_patient_effect_tolerance", UNIT),
    ];
    const PRIOR_SCALES: &'static [&'static str] = &[
        "intercept_prior_sd",
        "group_effect_prior_sd",
        "gender_effect_prior_sd",
        "patient_log_odds_sd_prior_sd",
        "slide_concentration_prior_sd",
    ];
    const NEST_PARAMETERS: bool = true;
    const PATIENT_EFFECTS: &'static [PatientEffect<Self::Patient>] = &[
        PatientEffect {
            name: "patient_probabilities",
            shift_name: Some("patient_probability_rms_standardized_shift"),
            tolerance: 4,
            summary: |unit| unit.posterior_probability,
        },
        PatientEffect {
            name: "patient_random_effects",
            shift_name: Some("patient_random_effect_rms_standardized_shift"),
            tolerance: 5,
            summary: |unit| unit.random_log_odds_effect,
        },
    ];

    type Request = BetaBinomialGroupGenderSlideHierarchyWorkerRequest;
    type ModelIr = BetaBinomialGroupGenderSlideHierarchyModelIr;
    type Input = BetaBinomialGroupGenderSlideHierarchyInputIdentity;
    type Fit = BetaBinomialGroupGenderSlideHierarchyWorkerResult;
    type Patient = BetaBinomialGroupGenderSlidePatientPosterior;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64) {
        (request.model, request.sampling.seed)
    }

    fn parameters(fit: &Self::Fit) -> Vec<Parameter> {
        let posterior = &fit.posterior;
        parameters_by_field!(posterior;
            0: [reference_group_reference_gender_probability, comparison_group_reference_gender_probability, reference_group_comparison_gender_probability, comparison_group_comparison_gender_probability, marginal_reference_group_probability, marginal_comparison_group_probability, marginal_probability_difference_comparison_minus_reference],
            1: [intercept_log_odds, group_log_odds_effect, gender_log_odds_effect, group_odds_ratio, gender_odds_ratio],
            2: [patient_log_odds_sd],
            3: [slide_concentration],
        )
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.patients
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.patient_id == right.patient_id
            && left.group == right.group
            && left.gender == right.gender
            && left.slide_count == right.slide_count
            && left.successes == right.successes
            && left.trials == right.trials
    }
}
