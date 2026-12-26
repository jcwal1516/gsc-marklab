use std::path::PathBuf;

use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::protocol::conditional_multitype_mark_sbc::{
    Design, Output, WorkerRequest, WorkerResult,
};
use marklab_bayes::protocol::replicated_conditional_multitype_mark_sbc::Resources;

use super::conditional_multitype_mark::{ConditionalMarkLimitArgs, ConditionalMarkModelArgs};
use super::conditional_multitype_mark_sbc::EnumerationArgs;
use super::cross_backend::{self, sbc_worker};
use super::replicated_conditional_multitype_mark::{self, Args as FitArgs, MarkHierarchyPriorArgs};
use super::{CliError, PosteriorSamplingArgs};

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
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
    /// Number of simulated datasets used for posterior calibration.
    #[arg(long)]
    replicates: u32,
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
    /// Upper bound on tree depth.
    #[arg(long)]
    maximum_tree_depth: u32,
    /// Upper bound on states per pattern.
    #[arg(long)]
    maximum_states_per_pattern: u64,
    #[command(flatten)]
    enumeration: EnumerationArgs,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    const LABEL: &str = "replicated conditional-mark";
    let limits = args.enumeration;
    let controls = limits.acceptance.valid_controls(args.replicates, LABEL)?;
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
        maximum_tree_depth: args.maximum_tree_depth,
        timeout_seconds: limits.timeout_seconds,
        out: PathBuf::new(),
    })?;
    let fit = prepared.request();
    let points_per_pattern = fit.patterns[0].point_count;
    if !(6..=8).contains(&points_per_pattern)
        || fit
            .patterns
            .iter()
            .any(|pattern| pattern.point_count != points_per_pattern)
        || fit.type_ids.len() > 4
    {
        return Err(CliError::Input(
            "exact replicated conditional-mark SBC requires six to eight sites per pattern, equal pattern sizes, and at most four types"
                .into(),
        ));
    }
    let design = Design::replicated(fit);
    let sites_and_edges = (fit.points.len() + fit.edges.len()) as u64;
    let resources = Resources {
        maximum_states_per_pattern: args.maximum_states_per_pattern,
        states_per_pattern: design.states(),
        points_per_pattern,
        pattern_count: fit.patterns.len(),
        maximum_enumeration_work: limits.maximum_enumeration_work,
        enumeration_work: u64::from(args.replicates) * design.states() * sites_and_edges,
        maximum_enumeration_bytes: limits.maximum_enumeration_bytes,
        enumeration_bytes: design.enumeration_bytes(),
        maximum_total_iterations: limits.maximum_total_iterations,
        total_iterations: design.iterations(args.replicates),
        maximum_output_bytes: 4 * 1_048_576,
        timeout_seconds: limits.timeout_seconds,
    };
    if resources.states_per_pattern > resources.maximum_states_per_pattern
        || resources.enumeration_work > resources.maximum_enumeration_work
        || resources.enumeration_bytes > resources.maximum_enumeration_bytes
        || resources.total_iterations > resources.maximum_total_iterations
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
    "marklab_numpyro_replicated_conditional_multitype_mark_sbc_worker.py"
);
