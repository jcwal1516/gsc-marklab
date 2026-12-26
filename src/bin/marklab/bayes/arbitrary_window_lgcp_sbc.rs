use std::path::PathBuf;

use marklab_bayes::protocol::arbitrary_window_lgcp_sbc::{SbcResult, WorkerRequest, WorkerResult};

use super::arbitrary_window_ipp::{
    ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_lgcp_fit::{self, LgcpFieldArgs, LgcpPredictionArgs};
use super::cli_schema::SbcAcceptance;
use super::cross_backend::{self, sbc_worker};
use super::{worker_identity, ArbitraryWindowLgcpFitArgs, CliError, PosteriorSamplingArgs};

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
    #[command(flatten)]
    acceptance: SbcAcceptance,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Box<Arguments>) -> Result<(), CliError> {
    let controls = arguments.acceptance.controls(arguments.replicates);
    let timeout_seconds = arguments.timeout_seconds;
    let prepared = arbitrary_window_lgcp_fit::prepare(ArbitraryWindowLgcpFitArgs {
        inputs: arguments.inputs,
        priors: arguments.priors,
        field: arguments.field,
        nuts: arguments.nuts,
        limits: arguments.limits,
        maximum_draw_node_work: arguments.maximum_draw_node_work,
        prediction: arguments.prediction,
        timeout_seconds,
        out: PathBuf::new(),
    })?;
    cross_backend::sbc(timeout_seconds, &arguments.out, |worker| {
        let repository = marklab::backend::python_backend_assets_root()?;
        let gridded = worker_identity(&repository, "marklab_numpyro_gridded_lgcp_sbc_worker.py")?;
        Ok(WorkerRequest::new(
            &prepared.request,
            &prepared.request_sha256,
            controls,
            worker.environment_lock_sha256,
            worker.worker_sha256,
            gridded.worker_sha256,
            timeout_seconds,
        )?)
    })
}

sbc_worker!(
    WorkerRequest<'_>,
    WorkerResult,
    SbcResult,
    "marklab_numpyro_arbitrary_window_lgcp_sbc_worker.py"
);
