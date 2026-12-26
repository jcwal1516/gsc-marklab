use std::path::PathBuf;

use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_inferred_kernel_agreement::agreement;
use marklab_bayes::sha256_hex;

use super::numpyro_replay::{self, check_tree_depths, FieldThresholdArgs};
use super::replicated_arbitrary_window_lgcp_fit::ReplicatedWindowPriorArgs;
use super::replicated_arbitrary_window_lgcp_inferred_kernel::InferredKernelPriorArgs;
use super::replicated_arbitrary_window_multitype_lgcp::{
    MultitypeLgcpLevelArgs, MultitypeLgcpLimitArgs,
};
use super::replicated_arbitrary_window_multitype_lgcp_inferred_kernel::{
    self, Args as FitArgs, Output as FitOutput,
};
use super::{publish_json, CliError, PosteriorSamplingArgs};
use crate::input_file::read_regular_file;

const MAXIMUM_RESULT_BYTES: u64 = 16 * 1_048_576;

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// Previously fitted PyMC result to use in the comparison.
    #[arg(long)]
    pymc_result: PathBuf,
    #[command(flatten)]
    fit: AgreementFitArgs,
    #[command(flatten)]
    thresholds: FieldThresholdArgs,
    /// Maximum NUTS tree depth for the NumPyro fit.
    #[arg(long)]
    numpyro_maximum_tree_depth: u32,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Debug, clap::Args)]
struct AgreementFitArgs {
    /// Per-node, per-type quadrature CSV (pattern_id, patient_id, group, type_id, count, ...).
    #[arg(long)]
    input: PathBuf,
    #[command(flatten)]
    levels: MultitypeLgcpLevelArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    kernel: InferredKernelPriorArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: MultitypeLgcpLimitArgs,
    /// Upper bound on kernel cube work.
    #[arg(long)]
    maximum_kernel_cube_work: u64,
    /// Upper bound on tree depth.
    #[arg(long)]
    maximum_tree_depth: u32,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
}

impl AgreementFitArgs {
    fn into_fit(self) -> FitArgs {
        FitArgs {
            input: self.input,
            levels: self.levels,
            priors: self.priors,
            kernel: self.kernel,
            nuts: self.nuts,
            limits: self.limits,
            maximum_kernel_cube_work: self.maximum_kernel_cube_work,
            maximum_tree_depth: self.maximum_tree_depth,
            timeout_seconds: self.timeout_seconds,
            out: PathBuf::new(),
        }
    }
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let thresholds = args
        .thresholds
        .checked("inferred multitype agreement controls are invalid")?;
    let depth = args.numpyro_maximum_tree_depth;
    check_tree_depths(&[depth], "NumPyro inferred multitype tree depth is invalid")?;
    let timeout_seconds = args.fit.timeout_seconds;
    let prepared =
        replicated_arbitrary_window_multitype_lgcp_inferred_kernel::prepare(args.fit.into_fit())?;
    let pymc: FitOutput = serde_json::from_slice(&read_regular_file(
        &args.pymc_result,
        MAXIMUM_RESULT_BYTES,
        "PyMC inferred multitype result is absent or oversized",
    )?)?;
    prepared.validate_result(&pymc)?;
    let source_request: serde_json::Value = serde_json::from_slice(prepared.request_bytes())?;
    let source_request_sha256 = sha256_hex(prepared.request_bytes());
    let (reply, replay) = numpyro_replay::execute_in_declared_order(
        "marklab_numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_worker.py",
        "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_request",
        source_request,
        &source_request_sha256,
        depth,
        timeout_seconds,
    )?;
    let report = agreement(pymc, reply, &replay, &thresholds).map_err(super::protocol_error)?;
    publish_json(&args.out, &report)
}
