use super::arbitrary_window_lgcp_fit;
use super::arbitrary_window_lgcp_fit::replicated_totals_valid;
use super::arbitrary_window_lgcp_fit::FitResult;
use super::arbitrary_window_lgcp_fit::InputIdentity;
use super::arbitrary_window_lgcp_fit::ResultNode;
use super::posterior_validation::{fit_state_valid, scalar_valid};
use super::replay_agreement::FieldThresholds;
use crate::agreement_metric::AgreementVerdict;
use crate::backend_versions::JAX_VERSION;
use crate::compare_elements;
use crate::compare_parameter;
use crate::AgreementStatus;
use crate::BackendContract;
use crate::BayesError;
use crate::ElementwiseAgreement;
use crate::FitState;
use crate::GriddedLgcpPosterior;
use crate::GriddedLgcpPosteriorPredictive;
use crate::McseScalarSummary;
use crate::ParameterAgreement;
use crate::PosteriorDiagnostics;
use crate::SamplingSummary;
use crate::WorkerBackend;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Deserialize;
use serde::Serialize;

#[derive(Serialize)]
pub struct NumpyroRequest<'a> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub source_backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: &'a str,
    pub source_request: &'a arbitrary_window_lgcp_fit::WorkerRequest,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroNode {
    node_id: String,
    pub latent_effect: McseScalarSummary,
    pub expected_count: McseScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroResult {
    format: String,
    version: u32,
    backend: WorkerBackend,
    source_backend: WorkerBackend,
    jax_version: String,
    input: InputIdentity,
    request_sha256: String,
    source_request_sha256: String,
    covariance_sha256: String,
    pub fit_state: FitState,
    sampling: SamplingSummary,
    posterior: GriddedLgcpPosterior,
    nodes: Vec<NumpyroNode>,
    diagnostics: PosteriorDiagnostics,
    posterior_predictive: GriddedLgcpPosteriorPredictive,
}

#[derive(Debug, Serialize)]
pub struct Comparison {
    pub intercept: ParameterAgreement,
    pub coefficient: ParameterAgreement,
    pub latent_effect: ElementwiseAgreement,
    pub expected_count: ElementwiseAgreement,
    node_count: usize,
    maximum_standardized_difference: f64,
    minimum_parameter_tolerance: f64,
    minimum_field_tolerance: f64,
}

#[derive(Debug, Serialize)]
pub struct AgreementResult {
    pub format: String,
    pub version: u32,
    pub input: InputIdentity,
    pub covariance_sha256: String,
    pub fit_state: FitState,
    pub agreement_status: AgreementStatus,
    pub pymc: FitResult,
    pub numpyro: NumpyroResult,
    pub comparison: Comparison,
    pub statistical_unit: StatisticalUnit,
    pub claim_status: ClaimStatus,
}

pub fn validate_numpyro(
    result: &NumpyroResult,
    request: &NumpyroRequest<'_>,
    request_sha256: &str,
    pymc: &FitResult,
) -> Result<(), BayesError> {
    let policy = &request.source_request.source_request.diagnostic_policy;
    let nodes_valid = result.nodes.len() == pymc.nodes.len()
        && result
            .nodes
            .iter()
            .zip(&pymc.nodes)
            .all(|(result, source)| {
                result.node_id == source.node_id
                    && scalar_valid(&result.latent_effect, false)
                    && scalar_valid(&result.expected_count, true)
            });
    let predictive = &result.posterior_predictive;
    if result.format != "marklab.numpyro_arbitrary_window_lgcp_result"
        || result.version != 1
        || !result.backend.matches(&request.backend)
        || !result.source_backend.matches(&request.source_backend)
        || result.jax_version != JAX_VERSION
        || result.input != pymc.input
        || result.request_sha256 != request_sha256
        || result.source_request_sha256 != request.source_request_sha256
        || result.covariance_sha256 != request.source_request.covariance_sha256
        || !result
            .sampling
            .matches(&request.source_request.source_request.sampling)
        || !scalar_valid(&result.posterior.intercept, false)
        || !scalar_valid(&result.posterior.coefficient, false)
        || !nodes_valid
        || predictive.observed_total_count
            != request
                .source_request
                .nodes
                .iter()
                .map(|node| node.count)
                .sum::<u64>()
        || !replicated_totals_valid(predictive)
        || !fit_state_valid(result.fit_state, &result.diagnostics, policy)
    {
        return Err(BayesError::WorkerContract(
            "NumPyro arbitrary-window LGCP result identity or diagnostics differ".into(),
        ));
    }
    Ok(())
}

pub fn agreement(
    pymc: FitResult,
    numpyro: NumpyroResult,
    request: &NumpyroRequest<'_>,
    request_sha256: &str,
    thresholds: &FieldThresholds,
) -> Result<AgreementResult, BayesError> {
    validate_numpyro(&numpyro, request, request_sha256, &pymc)?;
    let comparison = compare(&pymc, &numpyro, thresholds);
    let agrees = comparison.intercept.passes
        && comparison.coefficient.passes
        && comparison.latent_effect.passes
        && comparison.expected_count.passes;
    let verdict = AgreementVerdict::new(pymc.fit_state, numpyro.fit_state, agrees);
    Ok(AgreementResult {
        format: "marklab.arbitrary_window_lgcp_backend_agreement".into(),
        version: 1,
        input: pymc.input.clone(),
        covariance_sha256: request.source_request.covariance_sha256.clone(),
        fit_state: verdict.fit_state,
        agreement_status: verdict.agreement_status,
        pymc,
        numpyro,
        comparison,
        statistical_unit: StatisticalUnit::OneObservedPointPattern,
        claim_status: verdict.claim_status,
    })
}

fn compare(pymc: &FitResult, numpyro: &NumpyroResult, thresholds: &FieldThresholds) -> Comparison {
    let maximum_standardized_difference = thresholds.maximum_standardized_difference;
    let parameter = |pymc, numpyro| {
        compare_parameter(
            pymc,
            numpyro,
            maximum_standardized_difference,
            thresholds.minimum_parameter_tolerance,
        )
    };
    let field = |select: fn(&ResultNode) -> McseScalarSummary,
                 numpyro_select: fn(&NumpyroNode) -> McseScalarSummary| {
        compare_elements(
            pymc.nodes
                .iter()
                .map(select)
                .zip(numpyro.nodes.iter().map(numpyro_select)),
            maximum_standardized_difference,
            thresholds.minimum_field_tolerance,
        )
    };
    Comparison {
        intercept: parameter(&pymc.posterior.intercept, &numpyro.posterior.intercept),
        coefficient: parameter(&pymc.posterior.coefficient, &numpyro.posterior.coefficient),
        latent_effect: field(|node| node.latent_effect, |node| node.latent_effect),
        expected_count: field(|node| node.expected_count, |node| node.expected_count),
        node_count: pymc.nodes.len(),
        maximum_standardized_difference,
        minimum_parameter_tolerance: thresholds.minimum_parameter_tolerance,
        minimum_field_tolerance: thresholds.minimum_field_tolerance,
    }
}
