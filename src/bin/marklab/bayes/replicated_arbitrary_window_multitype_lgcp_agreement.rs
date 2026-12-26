use std::path::PathBuf;

use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_agreement::agreement;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::numpyro_replay::{self, FieldThresholdArgs};
use super::replicated_arbitrary_window_lgcp_fit::ReplicatedWindowPriorArgs;
use super::replicated_arbitrary_window_multitype_lgcp::{
    self, Args as FitArgs, MultitypeLgcpLevelArgs, MultitypeLgcpLimitArgs, Output as FitOutput,
};
use super::{publish_json, CliError, PosteriorSamplingArgs};
use crate::input_file::read_regular_file;

const MAXIMUM_RESULT_BYTES: u64 = 16 * 1_048_576;

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// Previously fitted PyMC result to use in the comparison.
    #[arg(long)]
    pymc_result: PathBuf,
    /// Per-node, per-type quadrature CSV (pattern_id, patient_id, group, type_id, count, ...).
    #[arg(long)]
    input: PathBuf,
    #[command(flatten)]
    levels: MultitypeLgcpLevelArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: MultitypeLgcpLimitArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    #[command(flatten)]
    thresholds: FieldThresholdArgs,
    /// Maximum NUTS tree depth for the NumPyro fit.
    #[arg(long)]
    numpyro_maximum_tree_depth: u32,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let thresholds = args
        .thresholds
        .checked("replicated multitype LGCP agreement controls are invalid")?;
    let prepared = replicated_arbitrary_window_multitype_lgcp::prepare(FitArgs {
        input: args.input,
        levels: args.levels,
        priors: args.priors,
        field: args.field,
        nuts: args.nuts,
        limits: args.limits,
        timeout_seconds: args.timeout_seconds,
        out: PathBuf::new(),
    })?;
    let pymc: FitOutput = serde_json::from_slice(&read_regular_file(
        &args.pymc_result,
        MAXIMUM_RESULT_BYTES,
        "PyMC replicated multitype LGCP result is absent or oversized",
    )?)?;
    prepared.validate_result(&pymc)?;
    let depth = args.numpyro_maximum_tree_depth;
    let (reply, replay) =
        numpyro_replay::execute_replicated_multitype_lgcp(&prepared, depth, args.timeout_seconds)?;
    let report = agreement(pymc, reply, &replay, &thresholds).map_err(super::protocol_error)?;
    publish_json(&args.out, &report)
}
