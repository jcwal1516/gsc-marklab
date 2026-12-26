use std::path::PathBuf;

use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_inferred_kernel_agreement::agreement;

use super::numpyro_replay::{self, check_tree_depths, FieldThresholdArgs};
use super::replicated_arbitrary_window_lgcp_fit::{
    ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::replicated_arbitrary_window_lgcp_inferred_kernel::{self, InferredKernelPriorArgs};
use super::{publish_json, CliError, PosteriorSamplingArgs};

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
    #[command(flatten)]
    thresholds: FieldThresholdArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let invalid = "inferred-kernel agreement controls are invalid";
    let depth = args.numpyro_maximum_tree_depth;
    check_tree_depths(&[args.pymc_maximum_tree_depth, depth], invalid)?;
    let thresholds = args.thresholds.checked(invalid)?;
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
            out: PathBuf::new(),
        },
    )?;
    let pymc = replicated_arbitrary_window_lgcp_inferred_kernel::execute(&prepared)?;
    let (numpyro, replay) = numpyro_replay::execute(
        "marklab_numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_worker.py",
        "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_request",
        prepared.request_bytes(),
        prepared.request_sha256(),
        depth,
        args.timeout_seconds,
    )?;
    let source = prepared.source_request();
    let report =
        agreement(pymc, numpyro, source, &replay, &thresholds).map_err(super::protocol_error)?;
    publish_json(&args.out, &report)
}
