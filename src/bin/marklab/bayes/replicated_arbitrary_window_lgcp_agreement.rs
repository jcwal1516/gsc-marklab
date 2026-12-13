pub(crate) use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_agreement::{
    compare, AgreementResult, NumpyroRequest, NumpyroResult,
};

use std::path::PathBuf;

use marklab_bayes::json_sha256;
use marklab_bayes::FitState;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::publish_json;
use super::replicated_arbitrary_window_lgcp_fit;
use super::replicated_arbitrary_window_lgcp_fit::ResultDocument;
use super::replicated_arbitrary_window_lgcp_fit::WorkerRequest;
use super::replicated_arbitrary_window_lgcp_fit::{
    ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::run_worker;
use super::worker_identity;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::AgreementStatus;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

const WORKER: &str = "marklab_numpyro_replicated_arbitrary_window_lgcp_worker.py";

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ReplicatedLgcpInputArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ReplicatedLgcpLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    /// Largest standardized difference accepted between backend estimates.
    #[arg(long)]
    maximum_standardized_difference: f64,
    /// Minimum absolute comparison tolerance for parameter.
    #[arg(long)]
    minimum_parameter_tolerance: f64,
    /// Minimum absolute comparison tolerance for field.
    #[arg(long)]
    minimum_field_tolerance: f64,
    /// Maximum NUTS tree depth for the NumPyro fit.
    #[arg(long)]
    numpyro_maximum_tree_depth: u32,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Arguments) -> Result<(), CliError> {
    for value in [
        arguments.maximum_standardized_difference,
        arguments.minimum_parameter_tolerance,
        arguments.minimum_field_tolerance,
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(CliError::Input(
                "replicated LGCP agreement controls are invalid".into(),
            ));
        }
    }
    if !(10..=14).contains(&arguments.numpyro_maximum_tree_depth) {
        return Err(CliError::Input(
            "NumPyro replicated LGCP tree-depth bound is invalid".into(),
        ));
    }
    let prepared = replicated_arbitrary_window_lgcp_fit::prepare(
        crate::bayes::ReplicatedArbitraryWindowLgcpFitArgs {
            inputs: arguments.inputs,
            priors: arguments.priors,
            field: arguments.field,
            nuts: arguments.nuts,
            limits: arguments.limits,
            maximum_draw_node_work: arguments.maximum_draw_node_work,
            timeout_seconds: arguments.timeout_seconds,
            out: std::path::PathBuf::new(),
        },
    )?;
    let pymc = replicated_arbitrary_window_lgcp_fit::execute(&prepared)?;
    let numpyro = execute_numpyro(
        &prepared.request,
        &prepared.request_sha256,
        arguments.numpyro_maximum_tree_depth,
        arguments.timeout_seconds,
    )?;
    validate_numpyro(
        &numpyro,
        &prepared.request,
        &prepared.request_sha256,
        arguments.numpyro_maximum_tree_depth,
        &pymc,
    )?;
    let comparison = compare(
        &pymc,
        &numpyro,
        arguments.maximum_standardized_difference,
        arguments.minimum_parameter_tolerance,
        arguments.minimum_field_tolerance,
    );
    let complete = pymc.fit_state == FitState::Complete
        && numpyro.fit_state == FitState::Complete
        && comparison.all_pass;
    publish_json(
        &arguments.out,
        &AgreementResult {
            format: "marklab.replicated_arbitrary_window_lgcp_backend_agreement".into(),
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
            assumptions: vec![
                "same_exact_patients_patterns_windows_nodes_priors_draws_target_accept_and_seed"
                    .into(),
                "numpyro_tree_depth_capacity_is_explicit_and_sampler_specific".into(),
                "independent_pymc_and_numpyro_nuts_implementations".into(),
                "patients_not_patterns_nodes_or_cells_are_population_replicates".into(),
            ],
            finite_result_policy: "both_backends_finite_complete_and_monte_carlo_compatible".into(),
            claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
        },
    )
}

fn execute_numpyro(
    source: &WorkerRequest,
    source_sha256: &str,
    maximum_tree_depth: u32,
    timeout_seconds: u64,
) -> Result<NumpyroResult, CliError> {
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = NumpyroRequest {
        format: "marklab.numpyro_replicated_arbitrary_window_lgcp_request",
        version: 1,
        backend: identity.contract("numpyro", NUMPYRO_VERSION),
        jax_version: JAX_VERSION,
        source_request_sha256: source_sha256,
        source_request: source,
        maximum_tree_depth,
    };
    let bytes = serde_json::to_vec(&request)?;
    let output = run_worker(repository, WORKER, &bytes, timeout_seconds)?;
    serde_json::from_slice(&output).map_err(Into::into)
}

fn validate_numpyro(
    result: &NumpyroResult,
    source: &WorkerRequest,
    source_sha256: &str,
    maximum_tree_depth: u32,
    pymc: &ResultDocument,
) -> Result<(), CliError> {
    let repository = marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(&repository, WORKER)?;
    let backend = identity.contract("numpyro", NUMPYRO_VERSION);
    let request = NumpyroRequest {
        format: "marklab.numpyro_replicated_arbitrary_window_lgcp_request",
        version: 1,
        backend: backend.clone(),
        jax_version: JAX_VERSION,
        source_request_sha256: source_sha256,
        source_request: source,
        maximum_tree_depth,
    };
    let request_sha256 = json_sha256(&request)?;
    marklab_bayes::protocol::replicated_arbitrary_window_lgcp_agreement::validate_numpyro(
        result,
        source,
        source_sha256,
        maximum_tree_depth,
        pymc,
        &backend,
        &request_sha256,
    )
    .map_err(super::protocol_error)
}
