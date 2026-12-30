use std::iter::once;
use std::path::PathBuf;

use marklab_bayes::cross_check::POSITIVE;
use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_agreement::{
    validate_numpyro, NumpyroView,
};
use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_sensitivity::{
    standardized_shifts, Output, Resources, ScenarioOutput,
};
use marklab_bayes::protocol::scenario_shift::grid_fit_state;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Deserialize;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::cross_backend::{fit_scenarios, scale_scenarios, total_work};
use super::numpyro_replay;
use super::publish_json;
use super::replicated_arbitrary_window_lgcp_fit::ReplicatedWindowPriorArgs;
use super::replicated_arbitrary_window_multitype_lgcp::{
    prepare, Args as FitArgs, MultitypeLgcpLevelArgs, MultitypeLgcpLimitArgs, Output as FitOutput,
};
use super::CliError;
use super::NutsArgs;

const LABEL: &str = "replicated multitype LGCP";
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
    nuts: NutsArgs,
    #[command(flatten)]
    limits: MultitypeLgcpLimitArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Maximum NUTS tree depth for the NumPyro fit.
    #[arg(long)]
    numpyro_maximum_tree_depth: u32,
    /// Maximum concurrent scenario refits (1–4).
    #[arg(long)]
    maximum_processes: usize,
    /// Upper bound on chains × draws per chain × node-by-type rows, summed over all non-baseline fits.
    #[arg(long)]
    maximum_total_draw_node_type_work: u64,
    /// Posterior change, in standard-deviation units, considered material.
    #[arg(long)]
    materiality_standard_deviations: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let maximum_tree_depth = args.numpyro_maximum_tree_depth;
    if !(10..=14).contains(&maximum_tree_depth)
        || !(1..=4).contains(&args.maximum_processes)
        || args.maximum_total_draw_node_type_work == 0
        || !POSITIVE.contains(&args.materiality_standard_deviations)
    {
        return Err(CliError::Input(
            "replicated multitype LGCP sensitivity controls are invalid".into(),
        ));
    }
    let model = FitArgs {
        input: args.input,
        levels: args.levels,
        priors: args.priors,
        field: args.field,
        nuts: args.nuts,
        limits: args.limits,
        timeout_seconds: args.timeout_seconds,
        out: PathBuf::new(),
    };
    let baseline_request = prepare(model.clone())?;
    let baseline: FitOutput = serde_json::from_slice(&crate::input_file::read_regular_file(
        &args.pymc_result,
        MAXIMUM_RESULT_BYTES,
        "PyMC multitype LGCP result is absent or oversized",
    )?)?;
    baseline_request.validate_result(&baseline)?;
    let mut scenarios = scale_scenarios(
        &model,
        &[
            "patient_scale",
            "pattern_scale",
            "field_amplitude",
            "field_length",
        ],
        [("half", 0.5), ("double", 2.0)],
        |model| {
            vec![
                &mut model.priors.patient_sd_prior_scale,
                &mut model.priors.pattern_sd_prior_scale,
                &mut model.field.field_amplitude,
                &mut model.field.field_length_scale_um,
            ]
        },
    );
    // The saved PyMC result is the baseline.
    scenarios.remove(0);
    let work_per_scenario = baseline_request.draw_node_type_work();
    let total_work = total_work(
        LABEL,
        work_per_scenario,
        scenarios.len(),
        args.maximum_total_draw_node_type_work,
    )?;
    let fits = fit_scenarios(
        LABEL,
        &scenarios,
        args.maximum_processes,
        |model| prepare(model.clone()),
        |prepared| prepared.input_sha256().to_owned(),
        |prepared| {
            let (fit, replay) = numpyro_replay::execute_replicated_multitype_lgcp(
                &prepared,
                maximum_tree_depth,
                args.timeout_seconds,
            )?;
            let view = NumpyroView::deserialize(&fit)?;
            validate_numpyro(&view, &baseline, &replay).map_err(super::protocol_error)?;
            Ok((fit, view))
        },
    )?;
    let fit_state =
        grid_fit_state(once(baseline.fit_state).chain(fits.iter().map(|(_, view)| view.fit_state)));
    let scenarios = scenarios
        .into_iter()
        .zip(fits)
        .map(|((scenario, model), (fit, view))| {
            let shifts = standardized_shifts(&baseline, &view);
            let [group, difference, patients, patterns, hierarchy, expected_count] = shifts;
            ScenarioOutput {
                scenario,
                patient_sd_prior_scale: model.priors.patient_sd_prior_scale,
                pattern_sd_prior_scale: model.priors.pattern_sd_prior_scale,
                field_amplitude: model.field.field_amplitude,
                field_length_scale_um: model.field.field_length_scale_um,
                maximum_type_group_shift_sd: group,
                maximum_pairwise_group_difference_shift_sd: difference,
                maximum_patient_effect_shift_sd: patients,
                maximum_pattern_effect_shift_sd: patterns,
                maximum_hierarchy_scale_shift_sd: hierarchy,
                maximum_expected_count_shift_sd: expected_count,
                material_sensitivity: shifts
                    .iter()
                    .any(|shift| *shift >= args.materiality_standard_deviations),
                fit,
            }
        })
        .collect::<Vec<_>>();
    publish_json(
        &args.out,
        &Output {
            format: "marklab.replicated_arbitrary_window_multitype_lgcp_prior_kernel_sensitivity",
            version: 1,
            baseline_request_sha256: baseline.request_sha256,
            materiality_standard_deviations: args.materiality_standard_deviations,
            material_sensitivity: scenarios.iter().any(|row| row.material_sensitivity),
            fit_state,
            resources: Resources {
                scenario_count: scenarios.len(),
                maximum_processes: args.maximum_processes,
                per_scenario_draw_node_type_work: work_per_scenario,
                total_draw_node_type_work: total_work,
                maximum_total_draw_node_type_work: args.maximum_total_draw_node_type_work,
                timeout_seconds_per_process: args.timeout_seconds,
            },
            scenarios,
            statistical_unit: StatisticalUnit::Patient,
            assumptions: [
                "same_exact_data_types_windows_seed_likelihood_and_diagnostic_thresholds",
                "patient_pattern_and_fixed_kernel_controls_vary_one_at_a_time",
                "baseline_is_the_exact_typed_pymc_result",
                "scenario_refits_use_the_independent_numpyro_implementation",
                "materiality_is_standardized_by_baseline_pymc_posterior_sd",
            ],
            finite_result_policy: "every_scenario_summary_and_diagnostic_must_be_finite",
            claim_status: ClaimStatus::ExperimentalFixedHierarchyKernelSensitivity,
        },
    )
}
