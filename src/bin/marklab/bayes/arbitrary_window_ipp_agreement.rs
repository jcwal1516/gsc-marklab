pub(crate) use marklab_bayes::protocol::arbitrary_window_ipp_agreement::{
    compare, validate_numpyro, AgreementResult, NumpyroRequest, NumpyroResult,
};

use std::path::PathBuf;

use super::arbitrary_window_ipp::{
    ArbitraryWindowInputArgs, ArbitraryWindowLimitArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_ipp_fit;
use super::arbitrary_window_ipp_fit::PreparedArbitraryWindowIppFit;
use super::exchange;
use super::numpyro_replay::check_positive;
use super::publish_json;
use super::worker_identity;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPYRO_VERSION;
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
    check_positive(
        &[
            arguments.parameter_absolute_tolerance,
            arguments.total_count_absolute_tolerance,
        ],
        "arbitrary-window IPP agreement tolerances must be positive and finite",
    )?;
    let prepared =
        arbitrary_window_ipp_fit::prepare(arbitrary_window_ipp_fit::Parameters::from_groups(
            arguments.inputs,
            arguments.priors,
            arguments.nuts.spec(),
            &arguments.limits,
            arguments.maximum_draw_node_work,
            arguments.timeout_seconds,
        ))?;
    let pymc = arbitrary_window_ipp_fit::execute(&prepared)?;
    let numpyro = execute_numpyro(&prepared, arguments.timeout_seconds)?;
    let comparison = compare(
        &pymc,
        &numpyro,
        arguments.parameter_absolute_tolerance,
        arguments.total_count_absolute_tolerance,
    );
    let claim_status = if comparison.all_within_tolerance {
        ClaimStatus::ExperimentalCrossBackendAgreement
    } else {
        ClaimStatus::DiagnosticOnlyCrossBackendValidation
    };
    let result = AgreementResult {
        format: "marklab.arbitrary_window_ipp_backend_agreement".into(),
        version: 1,
        input: prepared.input_identity.clone(),
        pymc,
        numpyro,
        comparison,
        claim_status,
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
        backend: worker.contract("numpyro", NUMPYRO_VERSION),
        jax_version: JAX_VERSION,
        source_request_sha256: &prepared.request_sha256,
        source_request: &prepared.request,
    };
    let (result, request_sha256): (NumpyroResult, String) = exchange(
        repository,
        "marklab_numpyro_arbitrary_window_ipp_worker.py",
        &request,
        timeout_seconds,
    )?;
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
