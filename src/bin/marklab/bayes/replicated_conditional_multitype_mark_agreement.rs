use std::path::PathBuf;

use marklab_bayes::protocol::replicated_conditional_multitype_mark_agreement::agreement;

use super::conditional_multitype_mark::{ConditionalMarkLimitArgs, ConditionalMarkModelArgs};
use super::numpyro_replay::{self, check_tree_depths, MarkThresholdArgs};
use super::replicated_conditional_multitype_mark::{
    self, Args as FitArgs, MarkHierarchyPriorArgs, Output as FitOutput,
};
use super::{publish_json, CliError, PosteriorSamplingArgs};
use crate::input_file::read_regular_file;

const MAXIMUM_RESULT_BYTES: u64 = 8 * 1_048_576;

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// Previously fitted PyMC result to use in the comparison.
    #[arg(long)]
    pymc_result: PathBuf,
    /// CSV of points with pattern_id, patient_id, group, point_id, x_um, y_um and type_id.
    #[arg(long)]
    input: PathBuf,
    /// Group level used as the regression reference.
    #[arg(long)]
    reference_group: String,
    #[command(flatten)]
    model: ConditionalMarkModelArgs,
    #[command(flatten)]
    hierarchy: MarkHierarchyPriorArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    /// Upper bound on patients.
    #[arg(long)]
    maximum_patients: usize,
    /// Upper bound on patterns.
    #[arg(long)]
    maximum_patterns: usize,
    #[command(flatten)]
    limits: ConditionalMarkLimitArgs,
    /// Upper bound on working bytes.
    #[arg(long)]
    maximum_working_bytes: usize,
    /// Maximum NUTS tree depth for the PyMC fit.
    #[arg(long)]
    pymc_maximum_tree_depth: u32,
    /// Maximum NUTS tree depth for the NumPyro fit.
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
    let invalid = "replicated conditional-mark agreement controls are invalid";
    let depth = args.numpyro_maximum_tree_depth;
    check_tree_depths(&[args.pymc_maximum_tree_depth, depth], invalid)?;
    args.thresholds.check(invalid)?;
    let prepared = replicated_conditional_multitype_mark::prepare(FitArgs {
        input: args.input,
        reference_group: args.reference_group,
        model: args.model,
        hierarchy: args.hierarchy,
        nuts: args.nuts,
        maximum_patients: args.maximum_patients,
        maximum_patterns: args.maximum_patterns,
        limits: args.limits,
        maximum_working_bytes: args.maximum_working_bytes,
        maximum_tree_depth: args.pymc_maximum_tree_depth,
        timeout_seconds: args.timeout_seconds,
        out: PathBuf::new(),
    })?;
    let pymc: FitOutput = serde_json::from_slice(&read_regular_file(
        &args.pymc_result,
        MAXIMUM_RESULT_BYTES,
        "PyMC replicated conditional-mark result is absent or oversized",
    )?)?;
    prepared.validate_result(&pymc)?;
    let (reply, replay) = numpyro_replay::execute_replicated_conditional_mark(
        &prepared,
        depth,
        args.timeout_seconds,
    )?;
    let report = agreement(
        pymc,
        serde_json::from_value(reply)?,
        &replay,
        args.thresholds.maximum_standardized_difference,
        args.thresholds.minimum_absolute_tolerance,
    )
    .map_err(super::protocol_error)?;
    publish_json(&args.out, &report)
}
