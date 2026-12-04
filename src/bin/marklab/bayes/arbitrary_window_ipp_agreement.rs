pub(crate) use marklab_bayes::protocol::arbitrary_window_ipp_agreement::{
    compare, validate_numpyro, AgreementComparison, AgreementResult, NumpyroRequest, NumpyroResult,
};

use std::path::PathBuf;

use marklab_bayes::sha256_hex;
use marklab_bayes::BackendContract;
use marklab_bayes::FitState;

use super::arbitrary_window_ipp::{
    ArbitraryWindowInputArgs, ArbitraryWindowLimitArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_ipp_fit;
use super::arbitrary_window_ipp_fit::PreparedArbitraryWindowIppFit;
use super::publish_json;
use super::run_worker;
use super::worker_identity;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_core::backend::ClaimStatus;

#[derive(Debug, clap::Args)]
pub(crate) struct AgreementArguments {
    #[command(flatten)]
    inputs: ArbitraryWindowInputArgs,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    /// Absolute tolerance for comparing fitted parameter estimates.
    #[arg(long)]
    parameter_absolute_tolerance: f64,
    /// Absolute tolerance for differences in total event counts.
    #[arg(long)]
    total_count_absolute_tolerance: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Box<AgreementArguments>) -> Result<(), CliError> {
    if !arguments.parameter_absolute_tolerance.is_finite()
        || arguments.parameter_absolute_tolerance <= 0.0
        || !arguments.total_count_absolute_tolerance.is_finite()
        || arguments.total_count_absolute_tolerance <= 0.0
    {
        return Err(CliError::Input(
            "arbitrary-window IPP agreement tolerances must be positive and finite".into(),
        ));
    }
    let prepared =
        arbitrary_window_ipp_fit::prepare(crate::bayes::ArbitraryWindowIppFitParameters {
            events_path: arguments.inputs.events,
            quadrature_path: arguments.inputs.quadrature,
            window_path: arguments.inputs.window,
            intercept_prior_mean: arguments.priors.intercept_prior_mean,
            intercept_prior_sd: arguments.priors.intercept_prior_sd,
            coefficient_prior_mean: arguments.priors.coefficient_prior_mean,
            coefficient_prior_sd: arguments.priors.coefficient_prior_sd,
            sampling: arguments.nuts.spec(),
            maximum_events: arguments.limits.maximum_events,
            maximum_quadrature_nodes: arguments.limits.maximum_quadrature_nodes,
            maximum_draw_node_work: arguments.maximum_draw_node_work,
            timeout_seconds: arguments.timeout_seconds,
        })?;
    let pymc = arbitrary_window_ipp_fit::execute(&prepared)?;
    let numpyro = execute_numpyro(&prepared, arguments.timeout_seconds)?;
    let comparison = compare(
        &pymc,
        &numpyro,
        arguments.parameter_absolute_tolerance,
        arguments.total_count_absolute_tolerance,
    );
    let all_within_tolerance = pymc.fit_state == FitState::Complete
        && numpyro.fit_state == FitState::Complete
        && comparison.intercept.passes
        && comparison.coefficient.passes
        && comparison.total_expected_count.passes;
    let result = AgreementResult {
        format: "marklab.arbitrary_window_ipp_backend_agreement".into(),
        version: 1,
        input: prepared.input_identity.clone(),
        pymc,
        numpyro,
        comparison: AgreementComparison {
            all_within_tolerance,
            ..comparison
        },
        claim_status: ClaimStatus::ExperimentalCrossBackendAgreement,
    };
    publish_json(&arguments.out, &result)
}

fn execute_numpyro(
    prepared: &PreparedArbitraryWindowIppFit,
    timeout_seconds: u64,
) -> Result<NumpyroResult, CliError> {
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker = worker_identity(repository, "marklab_numpyro_arbitrary_window_ipp_worker.py")?;
    let request = NumpyroRequest {
        format: "marklab.numpyro_arbitrary_window_ipp_request",
        version: 1,
        backend: BackendContract {
            name: "numpyro",
            version: NUMPYRO_VERSION,
            python_version: PYTHON_VERSION,
            environment_lock_sha256: worker.environment_lock_sha256.clone(),
            worker_sha256: worker.worker_sha256.clone(),
        },
        jax_version: JAX_VERSION,
        source_request_sha256: &prepared.request_sha256,
        source_request: &prepared.request,
    };
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = sha256_hex(&request_bytes);
    let bytes = run_worker(
        repository,
        "marklab_numpyro_arbitrary_window_ipp_worker.py",
        &request_bytes,
        timeout_seconds,
    )?;
    let result: NumpyroResult = serde_json::from_slice(&bytes)?;
    validate_numpyro(
        &result,
        &request,
        &request_sha256,
        &prepared.request,
        &prepared.request_sha256,
    )
    .map_err(super::protocol_error)?;
    Ok(result)
}
