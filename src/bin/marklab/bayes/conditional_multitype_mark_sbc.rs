use std::path::PathBuf;

use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::protocol::conditional_multitype_mark_sbc::{
    Design, Output, Resources, WorkerRequest, WorkerResult,
};

use super::cli_schema::SbcAcceptance;
use super::conditional_multitype_mark::{
    self, Args as FitArgs, ConditionalMarkLimitArgs, ConditionalMarkModelArgs,
};
use super::cross_backend::{self, sbc_worker};
use super::{CliError, PosteriorSamplingArgs};

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// Exact CSV header point_id,x_um,y_um,type_id or all 12 CellViT columns (type from histologic_compartment).
    #[arg(long)]
    input: PathBuf,
    #[command(flatten)]
    model: ConditionalMarkModelArgs,
    /// Simulated datasets for posterior calibration (20–100).
    #[arg(long)]
    replicates: u32,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ConditionalMarkLimitArgs,
    /// Upper bound on working bytes.
    #[arg(long)]
    maximum_working_bytes: usize,
    /// Upper bound on tree depth.
    #[arg(long)]
    maximum_tree_depth: u32,
    /// Upper bound on states.
    #[arg(long)]
    maximum_states: u64,
    #[command(flatten)]
    enumeration: EnumerationArgs,
}

// Shared with the replicated model.
#[derive(Debug, clap::Args)]
pub(super) struct EnumerationArgs {
    /// Upper bound on enumeration work.
    #[arg(long)]
    pub(super) maximum_enumeration_work: u64,
    /// Upper bound on enumeration bytes.
    #[arg(long)]
    pub(super) maximum_enumeration_bytes: u64,
    /// Upper bound on total iterations.
    #[arg(long)]
    pub(super) maximum_total_iterations: u64,
    #[command(flatten)]
    pub(super) acceptance: SbcAcceptance,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(super) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(super) out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    const LABEL: &str = "conditional multitype";
    let limits = args.enumeration;
    let controls = limits.acceptance.valid_controls(args.replicates, LABEL)?;
    let prepared = conditional_multitype_mark::prepare(FitArgs {
        input: args.input,
        model: args.model,
        nuts: args.nuts,
        limits: args.limits,
        maximum_working_bytes: args.maximum_working_bytes,
        maximum_tree_depth: args.maximum_tree_depth,
        timeout_seconds: limits.timeout_seconds,
        out: PathBuf::new(),
    })?;
    let fit = prepared.request();
    if fit.points.len() > 10 || fit.type_ids.len() > 4 {
        return Err(CliError::Input(
            "exact conditional multitype SBC requires at most ten sites and four types".into(),
        ));
    }
    let design = Design::one_pattern(fit);
    let resources = Resources {
        maximum_states: args.maximum_states,
        state_count: design.states(),
        maximum_enumeration_work: limits.maximum_enumeration_work,
        enumeration_work: design.states() * (fit.points.len() + fit.edges.len()) as u64,
        maximum_enumeration_bytes: limits.maximum_enumeration_bytes,
        enumeration_bytes: design.enumeration_bytes(),
        maximum_total_iterations: limits.maximum_total_iterations,
        maximum_output_bytes: 2 * 1_048_576,
        timeout_seconds: limits.timeout_seconds,
    };
    if resources.state_count > resources.maximum_states
        || resources.enumeration_work > resources.maximum_enumeration_work
        || resources.enumeration_bytes > resources.maximum_enumeration_bytes
        || design.iterations(args.replicates) > resources.maximum_total_iterations
    {
        return Err(CliError::Input(format!(
            "{LABEL} SBC resource ceiling exceeded"
        )));
    }
    cross_backend::sbc(limits.timeout_seconds, &limits.out, |worker| {
        Ok(WorkerRequest::new(
            design,
            prepared.request_bytes(),
            prepared.request_sha256(),
            controls,
            resources,
            worker.contract("numpyro", NUMPYRO_VERSION),
        )?)
    })
}

sbc_worker!(
    WorkerRequest<'_, Resources>,
    WorkerResult,
    Output<Resources>,
    "marklab_numpyro_conditional_multitype_mark_sbc_worker.py"
);
