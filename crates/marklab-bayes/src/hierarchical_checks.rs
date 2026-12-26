use std::ops::RangeInclusive;

use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{CheckedModel, Field, Fields, Parameter, SensitivityKind, POSITIVE};
use crate::hierarchical::{GaussianHierarchyModelIr, GaussianHierarchyPosterior};
use crate::{
    GaussianHierarchyInputIdentity, GaussianHierarchyWorkerRequest,
    HierarchicalPosteriorPredictive, HierarchicalWorkerResult, PartialPoolingSummary,
    PosteriorDiagnostics,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_hierarchical_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_hierarchical_worker_result";

refit_request! {
    request: NumpyroHierarchyWorkerRequest,
    source: GaussianHierarchyWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro environment and worker identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroHierarchyWorkerResult,
    request: NumpyroHierarchyWorkerRequest,
    fit: HierarchicalWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro hierarchy result identity mismatch",
    summary: HierarchicalBackendSummary {
        posterior: GaussianHierarchyPosterior,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: HierarchicalPosteriorPredictive,
    }
    worker_only: {
        partial_pooling: Vec<PartialPoolingSummary>,
    }
}

pub struct HierarchicalNormal;

impl CheckedModel for HierarchicalNormal {
    const LABEL: &'static str = "hierarchical";
    const AGREEMENT_FORMAT: &'static str = "marklab.bayesian_hierarchical_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str = "marklab.bayesian_hierarchical_prior_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::HierarchicalPrior;
    const SENSITIVITY_FIELD: &'static str = "sensitivity_state";
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)] =
        &[("minimum_absolute_tolerance", POSITIVE)];
    const PRIOR_SCALES: &'static [&'static str] = &["between_patient_sd_prior", "global_prior_sd"];

    type Request = GaussianHierarchyWorkerRequest;
    type ModelIr = GaussianHierarchyModelIr;
    type Input = GaussianHierarchyInputIdentity;
    type Fit = HierarchicalWorkerResult;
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
        ])
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.partial_pooling
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.patient_id == right.patient_id
    }

    fn sensitivity_fields(request: &Self::Request) -> Fields {
        Fields(vec![(
            "known_sigma",
            Field::Number(request.model.likelihood.known_sigma),
        )])
    }
}
