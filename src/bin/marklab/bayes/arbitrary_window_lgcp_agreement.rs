use std::path::PathBuf;

use marklab_bayes::backend_versions::{JAX_VERSION, NUMPYRO_VERSION};
use marklab_bayes::protocol::arbitrary_window_lgcp_agreement::{agreement, NumpyroRequest};

use super::arbitrary_window_ipp::{
    ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_lgcp_fit::{self, LgcpFieldArgs, LgcpPredictionArgs};
use super::numpyro_replay::FieldThresholdArgs;
use super::{exchange, publish_json, worker_identity, CliError, PosteriorSamplingArgs};

const WORKER: &str = "marklab_numpyro_arbitrary_window_lgcp_worker.py";

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ArbitraryWindowMembershipInputArgs,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    #[command(flatten)]
    prediction: LgcpPredictionArgs,
    #[command(flatten)]
    thresholds: FieldThresholdArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Box<Arguments>) -> Result<(), CliError> {
    let invalid = "arbitrary-window LGCP agreement controls are invalid";
    let thresholds = arguments.thresholds.checked(invalid)?;
    if !(1.0..=10.0).contains(&thresholds.maximum_standardized_difference) {
        return Err(CliError::Input(invalid.into()));
    }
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
    let pymc = arbitrary_window_lgcp_fit::execute(&prepared)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker = worker_identity(repository, WORKER)?;
    let source_worker = worker_identity(repository, "marklab_numpyro_gridded_lgcp_worker.py")?;
    let request = NumpyroRequest {
        format: "marklab.numpyro_arbitrary_window_lgcp_request",
        version: 1,
        backend: worker.contract("numpyro", NUMPYRO_VERSION),
        source_backend: source_worker.contract("numpyro", NUMPYRO_VERSION),
        jax_version: JAX_VERSION,
        source_request_sha256: &prepared.request_sha256,
        source_request: &prepared.request,
    };
    let (numpyro, request_sha256) =
        exchange(repository, WORKER, &request, arguments.timeout_seconds)?;
    let report = agreement(pymc, numpyro, &request, &request_sha256, &thresholds)
        .map_err(super::protocol_error)?;
    publish_json(&arguments.out, &report)
}
