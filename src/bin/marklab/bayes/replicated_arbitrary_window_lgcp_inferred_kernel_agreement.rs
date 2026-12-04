pub(crate) use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_inferred_kernel_agreement::{NumpyroResult, Output, validate_numpyro, compare};

use std::path::PathBuf;

use marklab_bayes::sha256_hex;
use marklab_bayes::BackendContract;
use marklab_bayes::FitState;

use super::publish_json;
use super::replicated_arbitrary_window_lgcp_fit::{
    ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::replicated_arbitrary_window_lgcp_inferred_kernel;
use super::replicated_arbitrary_window_lgcp_inferred_kernel::InferredKernelPriorArgs;
use super::run_worker;
use super::worker_identity;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::AgreementStatus;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

const WORKER: &str = "marklab_numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_worker.py";

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    #[command(flatten)]
    inputs: ReplicatedLgcpInputArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    kernel: InferredKernelPriorArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ReplicatedLgcpLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    /// Upper bound on kernel cube work.
    #[arg(long)]
    maximum_kernel_cube_work: u64,
    /// Maximum NUTS tree depth for the PyMC fit.
    #[arg(long)]
    pymc_maximum_tree_depth: u32,
    /// Maximum NUTS tree depth for the NumPyro fit.
    #[arg(long)]
    numpyro_maximum_tree_depth: u32,
    /// Largest standardized difference accepted between backend estimates.
    #[arg(long)]
    maximum_standardized_difference: f64,
    /// Minimum absolute comparison tolerance for parameter.
    #[arg(long)]
    minimum_parameter_tolerance: f64,
    /// Minimum absolute comparison tolerance for field.
    #[arg(long)]
    minimum_field_tolerance: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    if !(10..=14).contains(&args.pymc_maximum_tree_depth)
        || !(10..=14).contains(&args.numpyro_maximum_tree_depth)
        || [
            args.maximum_standardized_difference,
            args.minimum_parameter_tolerance,
            args.minimum_field_tolerance,
        ]
        .into_iter()
        .any(|value| !value.is_finite() || value <= 0.0)
    {
        return Err(CliError::Input(
            "inferred-kernel agreement controls are invalid".into(),
        ));
    }
    let prepared = replicated_arbitrary_window_lgcp_inferred_kernel::prepare(
        crate::bayes::ReplicatedArbitraryWindowLgcpInferredKernelArgs {
            inputs: args.inputs,
            priors: args.priors,
            kernel: args.kernel,
            nuts: args.nuts,
            limits: args.limits,
            maximum_draw_node_work: args.maximum_draw_node_work,
            maximum_kernel_cube_work: args.maximum_kernel_cube_work,
            maximum_tree_depth: args.pymc_maximum_tree_depth,
            timeout_seconds: args.timeout_seconds,
            out: std::path::PathBuf::new(),
        },
    )?;
    let pymc = replicated_arbitrary_window_lgcp_inferred_kernel::execute(&prepared)?;
    let (numpyro, request_sha, expected_backend) = execute_numpyro(
        &prepared,
        args.numpyro_maximum_tree_depth,
        args.timeout_seconds,
    )?;
    validate_numpyro(
        &numpyro,
        prepared.source_request(),
        prepared.request_sha256(),
        &request_sha,
        &expected_backend,
        args.numpyro_maximum_tree_depth,
    )
    .map_err(super::protocol_error)?;
    let comparison = compare(
        &pymc,
        &numpyro,
        args.maximum_standardized_difference,
        args.minimum_parameter_tolerance,
        args.minimum_field_tolerance,
    );
    let complete = pymc.fit_state == FitState::Complete
        && numpyro.fit_state == FitState::Complete
        && comparison.all_pass;
    publish_json(
        &args.out,
        &Output {
            format: "marklab.replicated_arbitrary_window_lgcp_inferred_kernel_backend_agreement",
            version: 1,
            pymc,
            numpyro,
            comparison,
            fit_state: if complete {
                FitState::Complete
            } else {
                FitState::Nonconverged
            },
            agreement_status: if complete {
                AgreementStatus::AgreeWithinMonteCarloError
            } else {
                AgreementStatus::DiagnosticOnlyDisagreementOrNonconvergence
            },
            statistical_unit: StatisticalUnit::Patient,
            assumptions: [
                "same_exact_data_priors_draws_target_accept_and_seed",
                "independent_pymc_and_numpyro_dynamic_kernel_implementations",
                "sampler_tree_depth_capacities_are_explicit",
            ],
            finite_result_policy: "both_backends_finite_complete_and_monte_carlo_compatible",
            claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
        },
    )
}

fn request_value(
    prepared: &replicated_arbitrary_window_lgcp_inferred_kernel::PreparedReplicatedArbitraryWindowLgcpInferredKernel,
    backend: BackendContract,
    depth: u32,
) -> Result<serde_json::Value, CliError> {
    Ok(serde_json::json!({
        "format": "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_request",
        "version": 1,
        "backend": backend,
        "jax_version": JAX_VERSION,
        "source_request_sha256": prepared.request_sha256(),
        "source_request": serde_json::from_slice::<serde_json::Value>(prepared.request_bytes())?,
        "maximum_tree_depth": depth,
    }))
}

fn execute_numpyro(
    prepared: &replicated_arbitrary_window_lgcp_inferred_kernel::PreparedReplicatedArbitraryWindowLgcpInferredKernel,
    depth: u32,
    timeout: u64,
) -> Result<(NumpyroResult, String, BackendContract), CliError> {
    let repository = &marklab::backend::python_backend_assets_root()?;
    let backend = worker_identity(repository, WORKER)?.contract("numpyro", NUMPYRO_VERSION);
    let bytes = serde_json::to_vec(&request_value(prepared, backend.clone(), depth)?)?;
    let request_sha = sha256_hex(&bytes);
    let output = run_worker(repository, WORKER, &bytes, timeout)?;
    Ok((serde_json::from_slice(&output)?, request_sha, backend))
}
