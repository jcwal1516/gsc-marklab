pub(crate) use marklab_bayes::protocol::arbitrary_window_lgcp_sbc::{
    validate_outer, SbcResult, WorkerRequest, WorkerResult,
};

use std::path::PathBuf;

use marklab_bayes::sha256_hex;
use marklab_bayes::BackendContract;
use marklab_bayes::NumpyroGriddedLgcpSbcWorkerRequest;

use super::arbitrary_window_ipp::{
    ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_lgcp_fit;
use super::arbitrary_window_lgcp_fit::{LgcpFieldArgs, LgcpPredictionArgs};
use super::publish_json;
use super::run_worker;
use super::worker_identity;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_core::vocabulary::StatisticalUnit;

const WORKER: &str = "marklab_numpyro_arbitrary_window_lgcp_sbc_worker.py";

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ArbitraryWindowMembershipInputArgs,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    /// Number of simulated datasets used for posterior calibration.
    #[arg(long)]
    replicates: u32,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    #[command(flatten)]
    prediction: LgcpPredictionArgs,
    /// Smallest admitted p-value for simulation-based rank uniformity.
    #[arg(long)]
    minimum_rank_uniformity_p_value: f64,
    /// Smallest admitted empirical coverage of nominal 90% intervals.
    #[arg(long)]
    minimum_coverage_90: f64,
    /// Largest admitted empirical coverage of nominal 90% intervals.
    #[arg(long)]
    maximum_coverage_90: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Box<Arguments>) -> Result<(), CliError> {
    let prepared = arbitrary_window_lgcp_fit::prepare(crate::bayes::ArbitraryWindowLgcpFitArgs {
        inputs: arguments.inputs,
        priors: arguments.priors,
        field: arguments.field,
        nuts: arguments.nuts,
        limits: arguments.limits,
        maximum_draw_node_work: arguments.maximum_draw_node_work,
        prediction: arguments.prediction,
        timeout_seconds: arguments.timeout_seconds,
        out: std::path::PathBuf::new(),
    })?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker = worker_identity(repository, WORKER)?;
    let source_worker = worker_identity(repository, "marklab_numpyro_gridded_lgcp_sbc_worker.py")?;
    let source_sbc_request = NumpyroGriddedLgcpSbcWorkerRequest::new(
        prepared.request.source_request.clone(),
        arguments.replicates,
        arguments.minimum_rank_uniformity_p_value,
        arguments.minimum_coverage_90,
        arguments.maximum_coverage_90,
        worker.environment_lock_sha256.clone(),
        source_worker.worker_sha256.clone(),
        arguments.timeout_seconds,
    )?;
    let source_sbc_request_bytes = serde_json::to_vec(&source_sbc_request)?;
    let source_sbc_request_sha256 = sha256_hex(&source_sbc_request_bytes);
    let request = WorkerRequest {
        format: "marklab.numpyro_arbitrary_window_lgcp_sbc_request",
        version: 1,
        backend: BackendContract {
            name: "numpyro",
            version: NUMPYRO_VERSION,
            python_version: PYTHON_VERSION,
            environment_lock_sha256: worker.environment_lock_sha256.clone(),
            worker_sha256: worker.worker_sha256.clone(),
        },
        source_backend: source_sbc_request.backend.clone(),
        jax_version: JAX_VERSION,
        source_request_sha256: &prepared.request_sha256,
        source_request: &prepared.request,
        source_sbc_request_sha256: &source_sbc_request_sha256,
        source_sbc_request: &source_sbc_request,
    };
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = sha256_hex(&request_bytes);
    let bytes = run_worker(
        repository,
        WORKER,
        &request_bytes,
        arguments.timeout_seconds,
    )?;
    let worker_result: WorkerResult = serde_json::from_slice(&bytes)?;
    validate_outer(
        &worker_result,
        &request,
        &request_sha256,
        &source_sbc_request_sha256,
    )
    .map_err(super::protocol_error)?;
    worker_result
        .source_result
        .validate(&source_sbc_request, &source_sbc_request_sha256)?;
    let source = worker_result.source_result.into_result(source_sbc_request);
    publish_json(
        &arguments.out,
        &SbcResult {
            format: "marklab.arbitrary_window_lgcp_sbc".into(),
            version: 1,
            backend: worker_result.backend,
            source_backend: source.backend,
            jax_version: worker_result.jax_version,
            input: worker_result.input,
            covariance_sha256: worker_result.covariance_sha256,
            physical_latent_node_id: worker_result.physical_latent_node_id,
            sampling: source.sampling,
            calibration: source.calibration,
            resources: source.resources,
            fit_state: source.fit_state,
            replicates: source.replicates,
            failures: source.failures,
            diagnostics: source.diagnostics,
            request_sha256: worker_result.request_sha256,
            source_request_sha256: worker_result.source_request_sha256,
            source_sbc_request_sha256: worker_result.source_sbc_request_sha256,
            statistical_unit: StatisticalUnit::PriorGenerativePointPattern,
            claim_status: source.claim_status,
        },
    )
}
