use std::ops::RangeInclusive;

use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{
    CheckedModel, Parameter, PatientEffect, SensitivityKind, POSITIVE, PROBABILITY,
};
use crate::{
    BetaBinomialHierarchyInputIdentity, BetaBinomialHierarchyModelIr,
    BetaBinomialHierarchyPosterior, BetaBinomialHierarchyWorkerRequest,
    BetaBinomialHierarchyWorkerResult, BetaBinomialPatientPosterior,
    BetaBinomialPosteriorPredictive, PosteriorDiagnostics,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_beta_binomial_hierarchy_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_beta_binomial_hierarchy_worker_result";

refit_request! {
    request: NumpyroBetaBinomialHierarchyWorkerRequest,
    source: BetaBinomialHierarchyWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro beta-binomial identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroBetaBinomialHierarchyWorkerResult,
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

pub struct BetaBinomialHierarchy;

impl CheckedModel for BetaBinomialHierarchy {
    const LABEL: &'static str = "beta-binomial";
    const AGREEMENT_FORMAT: &'static str = "marklab.bayesian_beta_binomial_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str = "marklab.bayesian_beta_binomial_hierarchy_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::Prior;
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)] = &[
        ("minimum_probability_tolerance", PROBABILITY),
        ("minimum_concentration_tolerance", POSITIVE),
        ("minimum_patient_tolerance", PROBABILITY),
    ];
    const PRIOR_SCALES: &'static [&'static str] = &[
        "population_alpha",
        "population_beta",
        "concentration_prior_sd",
    ];
    const PATIENT_EFFECTS: &'static [PatientEffect<Self::Patient>] = &[PatientEffect {
        name: "patient_probabilities",
        shift_name: Some("patient_probability_rms_standardized_shift"),
        tolerance: 2,
        summary: |unit| unit.posterior_probability,
    }];

    type Request = BetaBinomialHierarchyWorkerRequest;
    type ModelIr = BetaBinomialHierarchyModelIr;
    type Input = BetaBinomialHierarchyInputIdentity;
    type Fit = BetaBinomialHierarchyWorkerResult;
    type Patient = BetaBinomialPatientPosterior;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64) {
        (request.model, request.sampling.seed)
    }

    fn parameters(fit: &Self::Fit) -> Vec<Parameter> {
        let posterior = &fit.posterior;
        Parameter::table([
            (
                "population_probability",
                "population_probability_standardized_shift",
                0,
                posterior.population_probability,
            ),
            (
                "concentration",
                "concentration_standardized_shift",
                1,
                posterior.concentration,
            ),
        ])
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.patients
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.patient_id == right.patient_id
            && left.successes == right.successes
            && left.trials == right.trials
    }
}
