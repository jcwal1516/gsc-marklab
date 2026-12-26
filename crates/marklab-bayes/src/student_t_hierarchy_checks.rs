use std::ops::RangeInclusive;

use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{CheckedModel, Parameter, PatientEffect, SensitivityKind, POSITIVE};
use crate::{
    GaussianHierarchyInputIdentity, PartialPoolingSummary, PosteriorDiagnostics,
    StudentTHierarchyModelIr, StudentTHierarchyPosterior, StudentTHierarchyPosteriorPredictive,
    StudentTHierarchyWorkerRequest, StudentTHierarchyWorkerResult,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_student_t_hierarchy_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_student_t_hierarchy_worker_result";

refit_request! {
    request: NumpyroStudentTHierarchyWorkerRequest,
    source: StudentTHierarchyWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro Student-t identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroStudentTHierarchyWorkerResult,
    request: NumpyroStudentTHierarchyWorkerRequest,
    fit: StudentTHierarchyWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro Student-t result identity mismatch",
    summary: StudentTHierarchyBackendSummary {
        posterior: StudentTHierarchyPosterior,
        partial_pooling: Vec<PartialPoolingSummary>,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: StudentTHierarchyPosteriorPredictive,
    }
}

pub struct StudentTHierarchy;

impl CheckedModel for StudentTHierarchy {
    const LABEL: &'static str = "Student-t";
    const AGREEMENT_FORMAT: &'static str = "marklab.bayesian_student_t_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str = "marklab.bayesian_student_t_hierarchy_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::Tail;
    const SENSITIVITY_FIELD: &'static str = "sensitivity_state";
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)] = &[
        ("minimum_location_scale_tolerance", POSITIVE),
        ("minimum_degrees_of_freedom_tolerance", POSITIVE),
        ("minimum_patient_tolerance", POSITIVE),
    ];
    const PRIOR_SCALES: &'static [&'static str] = &[
        "global_prior_sd",
        "between_patient_sd_prior",
        "observation_sd_prior",
        "degrees_of_freedom_excess_rate",
    ];
    const PATIENT_EFFECTS: &'static [PatientEffect<Self::Patient>] = &[PatientEffect {
        name: "patient_means",
        shift_name: None,
        tolerance: 2,
        summary: |unit| unit.posterior(),
    }];

    type Request = StudentTHierarchyWorkerRequest;
    type ModelIr = StudentTHierarchyModelIr;
    type Input = GaussianHierarchyInputIdentity;
    type Fit = StudentTHierarchyWorkerResult;
    type Patient = PartialPoolingSummary;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64) {
        (request.model, request.sampling.seed)
    }

    fn parameters(fit: &Self::Fit) -> Vec<Parameter> {
        let posterior = &fit.posterior;
        Parameter::table([
            (
                "global_mean",
                "global_mean_shift_standardized",
                0,
                posterior.global_mean,
            ),
            (
                "between_patient_sd",
                "between_patient_sd_shift_standardized",
                0,
                posterior.between_patient_sd,
            ),
            (
                "observation_sd",
                "observation_sd_shift_standardized",
                0,
                posterior.observation_sd,
            ),
            (
                "degrees_of_freedom",
                "degrees_of_freedom_shift_standardized",
                1,
                posterior.degrees_of_freedom,
            ),
        ])
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.partial_pooling
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.patient_id == right.patient_id
    }
}
