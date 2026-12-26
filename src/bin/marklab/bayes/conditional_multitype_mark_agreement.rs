use std::path::PathBuf;

use marklab_bayes::protocol::conditional_multitype_mark_agreement::agreement;

use super::conditional_multitype_mark::{
    self, Args as FitArgs, ConditionalMarkLimitArgs, ConditionalMarkModelArgs,
};
use super::numpyro_replay::{self, check_tree_depths, MarkThresholdArgs};
use super::{publish_json, CliError, PosteriorSamplingArgs};

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// Exact CSV header point_id,x_um,y_um,type_id or all 12 CellViT columns (type from histologic_compartment).
    #[arg(long)]
    input: PathBuf,
    #[command(flatten)]
    model: ConditionalMarkModelArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ConditionalMarkLimitArgs,
    /// Upper bound on working bytes.
    #[arg(long)]
    maximum_working_bytes: usize,
    /// PyMC NUTS tree depth limit (10–14).
    #[arg(long)]
    pymc_maximum_tree_depth: u32,
    /// NumPyro NUTS tree depth limit (10–14).
    #[arg(long)]
    numpyro_maximum_tree_depth: u32,
    #[command(flatten)]
    thresholds: MarkThresholdArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let invalid = "conditional multitype agreement controls are invalid";
    let depth = args.numpyro_maximum_tree_depth;
    check_tree_depths(&[args.pymc_maximum_tree_depth, depth], invalid)?;
    args.thresholds.check(invalid)?;
    let prepared = conditional_multitype_mark::prepare(FitArgs {
        input: args.input,
        model: args.model,
        nuts: args.nuts,
        limits: args.limits,
        maximum_working_bytes: args.maximum_working_bytes,
        maximum_tree_depth: args.pymc_maximum_tree_depth,
        timeout_seconds: args.timeout_seconds,
        out: PathBuf::new(),
    })?;
    let pymc = conditional_multitype_mark::execute_prepared(&prepared)?;
    let (numpyro, replay) = numpyro_replay::execute(
        "marklab_numpyro_conditional_multitype_mark_worker.py",
        "marklab.numpyro_conditional_multitype_mark_request",
        prepared.request_bytes(),
        prepared.request_sha256(),
        depth,
        args.timeout_seconds,
    )?;
    let report = agreement(
        pymc,
        numpyro,
        &replay,
        args.thresholds.maximum_standardized_difference,
        args.thresholds.minimum_absolute_tolerance,
    )
    .map_err(super::protocol_error)?;
    publish_json(&args.out, &report)
}
