use std::path::PathBuf;

use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_fit::WorkerRequest as FitRequest;
use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_sbc::{
    Diagnostics, Output, Replicate, WorkerRequest, WorkerResult, FIXED_KERNEL,
};

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::cli_schema::SbcAcceptance;
use super::cross_backend::{self, sbc_worker};
use super::replicated_arbitrary_window_lgcp_fit::{
    self, ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::{CliError, PosteriorSamplingArgs, ReplicatedArbitraryWindowLgcpFitArgs};

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ReplicatedLgcpInputArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    /// Number of simulated datasets used for posterior calibration.
    #[arg(long)]
    replicates: u32,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ReplicatedLgcpLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    #[command(flatten)]
    acceptance: SbcAcceptance,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Arguments) -> Result<(), CliError> {
    let controls = arguments
        .acceptance
        .valid_controls(arguments.replicates, "replicated LGCP")?;
    let prepared =
        replicated_arbitrary_window_lgcp_fit::prepare(ReplicatedArbitraryWindowLgcpFitArgs {
            inputs: arguments.inputs,
            priors: arguments.priors,
            field: arguments.field,
            nuts: arguments.nuts,
            limits: arguments.limits,
            maximum_draw_node_work: arguments.maximum_draw_node_work,
            timeout_seconds: arguments.timeout_seconds,
            out: PathBuf::new(),
        })?;
    cross_backend::sbc(arguments.timeout_seconds, &arguments.out, |worker| {
        Ok(WorkerRequest::new(
            &FIXED_KERNEL,
            &prepared.request,
            &prepared.request,
            &prepared.request_sha256,
            controls,
            worker.contract("numpyro", NUMPYRO_VERSION),
        ))
    })
}

sbc_worker!(
    WorkerRequest<'_, &FitRequest>,
    WorkerResult<Replicate, Diagnostics>,
    Output<Replicate, Diagnostics>,
    "marklab_numpyro_replicated_arbitrary_window_lgcp_sbc_worker.py"
);
