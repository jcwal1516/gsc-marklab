use serde::{Deserialize, Serialize};

use crate::agreement_metric::AgreementVerdict;
use crate::agreement_metric::{
    compare_elements, compare_parameter, ElementwiseAgreement, ParameterAgreement,
};
use crate::agreement_refit::{refit_payload, refit_request};
use crate::AgreementStatus;
use crate::ClaimStatus;
use crate::{
    gridded_lgcp_fit::{
        GriddedLgcpCellPosterior, GriddedLgcpFitInputIdentity, GriddedLgcpFitModelIr,
        GriddedLgcpFitWorkerRequest, GriddedLgcpFitWorkerResult, GriddedLgcpPosterior,
        GriddedLgcpPosteriorPredictive,
    },
    BayesError, FitState, McseScalarSummary, PosteriorDiagnostics, SamplingSummary, WorkerBackend,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_gridded_lgcp_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_gridded_lgcp_worker_result";

refit_request! {
    request: NumpyroGriddedLgcpWorkerRequest,
    source: GriddedLgcpFitWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro LGCP environment and worker identities must be SHA-256 digests",
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroGriddedLgcpWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: GriddedLgcpPosterior,
    pub cells: Vec<GriddedLgcpCellPosterior>,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: GriddedLgcpPosteriorPredictive,
    patterns: Vec<crate::GriddedLgcpPredictivePattern>,
}

refit_payload! {
    reply: NumpyroGriddedLgcpWorkerResult,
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
    worker_only: [patterns],
}

#[derive(Clone, Copy, Debug)]
pub struct GriddedLgcpAgreementPolicy {
    pub maximum_standardized_difference: f64,
    pub minimum_parameter_tolerance: f64,
    pub minimum_field_tolerance: f64,
}

impl GriddedLgcpAgreementPolicy {
    fn validate(self) -> Result<Self, BayesError> {
        if !self.maximum_standardized_difference.is_finite()
            || !(1.0..=10.0).contains(&self.maximum_standardized_difference)
            || !self.minimum_parameter_tolerance.is_finite()
            || self.minimum_parameter_tolerance <= 0.0
            || !self.minimum_field_tolerance.is_finite()
            || self.minimum_field_tolerance <= 0.0
        {
            return Err(BayesError::InvalidSpec(
                "gridded LGCP agreement controls are invalid".into(),
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Serialize)]
pub struct GriddedLgcpAgreementComparison {
    pub intercept: ParameterAgreement,
    pub coefficient: ParameterAgreement,
    pub latent_effect: ElementwiseAgreement,
    pub expected_count: ElementwiseAgreement,
    pub cell_count: usize,
    pub maximum_standardized_difference: f64,
    pub minimum_parameter_tolerance: f64,
    pub minimum_field_tolerance: f64,
}

#[derive(Debug, Serialize)]
pub struct GriddedLgcpAgreementResult {
    pub format: &'static str,
    pub version: u32,
    pub model: GriddedLgcpFitModelIr,
    pub input: GriddedLgcpFitInputIdentity,
    pub covariance_sha256: String,
    pub fit_state: FitState,
    pub agreement_status: AgreementStatus,
    pub pymc: GriddedLgcpBackendSummary,
    pub numpyro: GriddedLgcpBackendSummary,
    pub comparison: GriddedLgcpAgreementComparison,
    pub seed: u64,
    pub claim_status: ClaimStatus,
}

impl GriddedLgcpAgreementResult {
    pub fn new(
        source_request: GriddedLgcpFitWorkerRequest,
        input: GriddedLgcpFitInputIdentity,
        pymc: GriddedLgcpFitWorkerResult,
        numpyro: GriddedLgcpFitWorkerResult,
        policy: GriddedLgcpAgreementPolicy,
    ) -> Result<Self, BayesError> {
        let policy = policy.validate()?;
        if pymc.cells.len() != numpyro.cells.len() || pymc.cells.len() != source_request.cells.len()
        {
            return Err(BayesError::WorkerContract(
                "gridded LGCP backend cell dimensions differ".into(),
            ));
        }
        let intercept = compare_parameter(
            &pymc.posterior.intercept,
            &numpyro.posterior.intercept,
            policy.maximum_standardized_difference,
            policy.minimum_parameter_tolerance,
        );
        let coefficient = compare_parameter(
            &pymc.posterior.coefficient,
            &numpyro.posterior.coefficient,
            policy.maximum_standardized_difference,
            policy.minimum_parameter_tolerance,
        );
        let latent_effect = compare_field(
            &pymc.cells,
            &numpyro.cells,
            |cell| cell.latent_effect,
            policy,
        );
        let expected_count = compare_field(
            &pymc.cells,
            &numpyro.cells,
            |cell| cell.expected_count,
            policy,
        );
        let agrees =
            intercept.passes && coefficient.passes && latent_effect.passes && expected_count.passes;
        let verdict = AgreementVerdict::new(pymc.fit_state, numpyro.fit_state, agrees);
        Ok(Self {
            format: "marklab.bayesian_gridded_lgcp_cross_backend_agreement",
            version: 1,
            model: source_request.model,
            input,
            covariance_sha256: source_request.covariance_sha256,
            fit_state: verdict.fit_state,
            agreement_status: verdict.agreement_status,
            comparison: GriddedLgcpAgreementComparison {
                intercept,
                coefficient,
                latent_effect,
                expected_count,
                cell_count: pymc.cells.len(),
                maximum_standardized_difference: policy.maximum_standardized_difference,
                minimum_parameter_tolerance: policy.minimum_parameter_tolerance,
                minimum_field_tolerance: policy.minimum_field_tolerance,
            },
            pymc: GriddedLgcpBackendSummary::from_fit(pymc),
            numpyro: GriddedLgcpBackendSummary::from_fit(numpyro),
            seed: source_request.sampling.seed,
            claim_status: verdict.claim_status,
        })
    }
}

fn compare_field(
    pymc: &[GriddedLgcpCellPosterior],
    numpyro: &[GriddedLgcpCellPosterior],
    select: fn(&GriddedLgcpCellPosterior) -> McseScalarSummary,
    policy: GriddedLgcpAgreementPolicy,
) -> ElementwiseAgreement {
    compare_elements(
        pymc.iter()
            .zip(numpyro)
            .map(|(left, right)| (select(left), select(right))),
        policy.maximum_standardized_difference,
        policy.minimum_field_tolerance,
    )
}
