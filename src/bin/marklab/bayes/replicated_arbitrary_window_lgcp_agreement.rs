use std::path::PathBuf;

use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_agreement::agreement;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::numpyro_replay::{self, check_tree_depths, FieldThresholdArgs};
use super::replicated_arbitrary_window_lgcp_fit::{
    self, ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::{publish_json, CliError, PosteriorSamplingArgs};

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
    #[command(flatten)]
    thresholds: FieldThresholdArgs,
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
    let thresholds = arguments
        .thresholds
        .checked("replicated LGCP agreement controls are invalid")?;
    let depth = arguments.numpyro_maximum_tree_depth;
    check_tree_depths(
        &[depth],
        "NumPyro replicated LGCP tree-depth bound is invalid",
    )?;
    let prepared = replicated_arbitrary_window_lgcp_fit::prepare(
        crate::bayes::ReplicatedArbitraryWindowLgcpFitArgs {
            inputs: arguments.inputs,
            priors: arguments.priors,
            field: arguments.field,
            nuts: arguments.nuts,
            limits: arguments.limits,
            maximum_draw_node_work: arguments.maximum_draw_node_work,
            timeout_seconds: arguments.timeout_seconds,
            out: PathBuf::new(),
        },
    )?;
    let pymc = replicated_arbitrary_window_lgcp_fit::execute(&prepared)?;
    let (numpyro, replay) = numpyro_replay::execute_in_declared_order(
        "marklab_numpyro_replicated_arbitrary_window_lgcp_worker.py",
        "marklab.numpyro_replicated_arbitrary_window_lgcp_request",
        &prepared.request,
        &prepared.request_sha256,
        depth,
        arguments.timeout_seconds,
    )?;
    let report = agreement(pymc, numpyro, &prepared.request, &replay, &thresholds)
        .map_err(super::protocol_error)?;
    publish_json(&arguments.out, &report)
}
