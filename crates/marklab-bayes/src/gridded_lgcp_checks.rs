use std::ops::RangeInclusive;

use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{
    CheckedModel, Field, Fields, Parameter, PatientEffect, SensitivityKind, POSITIVE,
};
use crate::{
    GriddedLgcpCellPosterior, GriddedLgcpFitInputIdentity, GriddedLgcpFitModelIr,
    GriddedLgcpFitWorkerRequest, GriddedLgcpFitWorkerResult, GriddedLgcpPosterior,
    GriddedLgcpPosteriorPredictive, GriddedLgcpPredictivePattern, PosteriorDiagnostics,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_gridded_lgcp_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_gridded_lgcp_worker_result";

refit_request! {
    request: NumpyroGriddedLgcpWorkerRequest,
    source: GriddedLgcpFitWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro LGCP environment and worker identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroGriddedLgcpWorkerResult,
    request: NumpyroGriddedLgcpWorkerRequest,
    fit: GriddedLgcpFitWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro gridded LGCP result identity mismatch",
    summary: GriddedLgcpBackendSummary {
        posterior: GriddedLgcpPosterior,
        cells: Vec<GriddedLgcpCellPosterior>,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: GriddedLgcpPosteriorPredictive,
    }
    worker_only: { patterns: Vec<GriddedLgcpPredictivePattern>, }
}

pub struct GriddedLgcp;

impl CheckedModel for GriddedLgcp {
    const LABEL: &'static str = "gridded LGCP";
    const AGREEMENT_FORMAT: &'static str = "marklab.bayesian_gridded_lgcp_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str = "marklab.bayesian_gridded_lgcp_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::Kernel;
    const SENSITIVITY_FIELD: &'static str = "sensitivity_state";
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)] = &[
        ("minimum_parameter_tolerance", POSITIVE),
        ("minimum_field_tolerance", POSITIVE),
    ];
    const PRIOR_SCALES: &'static [&'static str] = &[
        "intercept_prior_sd",
        "coefficient_prior_sd",
        "field_amplitude",
        "field_length_scale_um",
    ];
    const PATIENT_EFFECTS: &'static [PatientEffect<Self::Patient>] = &[
        PatientEffect {
            name: "latent_effect",
            shift_name: Some("latent_effect_rms_shift_standardized"),
            tolerance: 1,
            summary: |unit| unit.latent_effect,
        },
        PatientEffect {
            name: "expected_count",
            shift_name: Some("expected_count_rms_shift_standardized"),
            tolerance: 1,
            summary: |unit| unit.expected_count,
        },
    ];
    const UNIT_COUNT_FIELD: Option<&'static str> = Some("cell_count");

    type Request = GriddedLgcpFitWorkerRequest;
    type ModelIr = GriddedLgcpFitModelIr;
    type Input = GriddedLgcpFitInputIdentity;
    type Fit = GriddedLgcpFitWorkerResult;
    type Patient = GriddedLgcpCellPosterior;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64) {
        (request.model, request.sampling.seed)
    }

    fn parameters(fit: &Self::Fit) -> Vec<Parameter> {
        let posterior = &fit.posterior;
        Parameter::table([
            (
                "intercept",
                "intercept_shift_standardized",
                0,
                posterior.intercept,
            ),
            (
                "coefficient",
                "coefficient_shift_standardized",
                0,
                posterior.coefficient,
            ),
        ])
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.cells
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.ix == right.ix && left.iy == right.iy && left.count == right.count
    }

    fn agreement_fields(request: &Self::Request) -> Fields {
        Fields(vec![(
            "covariance_sha256",
            Field::Text(request.covariance_sha256.clone()),
        )])
    }

    fn scenario_fields(request: &Self::Request) -> Fields {
        Self::agreement_fields(request)
    }
}
