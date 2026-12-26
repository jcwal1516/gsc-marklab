use std::path::PathBuf;

use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_inferred_kernel_sbc::{
    Diagnostics, Replicate, INFERRED_KERNEL,
};
use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_sbc::{
    Output, WorkerRequest, WorkerResult,
};

use super::cli_schema::SbcAcceptance;
use super::cross_backend::{self, sbc_worker};
use super::replicated_arbitrary_window_lgcp_fit::{
    ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::replicated_arbitrary_window_lgcp_inferred_kernel::{self, InferredKernelPriorArgs};
use super::{CliError, PosteriorSamplingArgs, ReplicatedArbitraryWindowLgcpInferredKernelArgs};

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    #[command(flatten)]
    inputs: ReplicatedLgcpInputArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    kernel: InferredKernelPriorArgs,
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
    /// Upper bound on kernel cube work.
    #[arg(long)]
    maximum_kernel_cube_work: u64,
    /// Upper bound on tree depth.
    #[arg(long)]
    maximum_tree_depth: u32,
    #[command(flatten)]
    acceptance: SbcAcceptance,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let controls = args
        .acceptance
        .valid_controls(args.replicates, "inferred-kernel replicated LGCP")?;
    let prepared = replicated_arbitrary_window_lgcp_inferred_kernel::prepare(
        ReplicatedArbitraryWindowLgcpInferredKernelArgs {
            inputs: args.inputs,
            priors: args.priors,
            kernel: args.kernel,
            nuts: args.nuts,
            limits: args.limits,
            maximum_draw_node_work: args.maximum_draw_node_work,
            maximum_kernel_cube_work: args.maximum_kernel_cube_work,
            maximum_tree_depth: args.maximum_tree_depth,
            timeout_seconds: args.timeout_seconds,
            out: PathBuf::new(),
        },
    )?;
    cross_backend::sbc(args.timeout_seconds, &args.out, |worker| {
        let source: serde_json::Value = serde_json::from_slice(prepared.request_bytes())?;
        Ok(WorkerRequest::new(
            &INFERRED_KERNEL,
            prepared.source_request(),
            source,
            prepared.request_sha256(),
            controls,
            worker.contract("numpyro", NUMPYRO_VERSION),
        ))
    })
}

sbc_worker!(
    WorkerRequest<'_, serde_json::Value>,
    WorkerResult<Replicate, Diagnostics>,
    Output<Replicate, Diagnostics>,
    "marklab_numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_sbc_worker.py"
);
