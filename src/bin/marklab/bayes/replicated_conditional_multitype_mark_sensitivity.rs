use std::iter::once;
use std::path::PathBuf;

use marklab_bayes::cross_check::POSITIVE;
use marklab_bayes::protocol::replicated_conditional_multitype_mark_agreement::{
    validate_numpyro, NumpyroResult,
};
use marklab_bayes::protocol::replicated_conditional_multitype_mark_sensitivity::{
    standardized_shifts, Output, Resources, ScenarioOutput,
};
use marklab_bayes::protocol::scenario_shift::grid_fit_state;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Deserialize;

use super::conditional_multitype_mark::{ConditionalMarkLimitArgs, ConditionalMarkModelArgs};
use super::cross_backend::{fit_scenarios, scale_scenarios, total_work};
use super::numpyro_replay;
use super::publish_json;
use super::replicated_conditional_multitype_mark::{
    prepare, Args as FitArgs, MarkHierarchyPriorArgs, Output as FitOutput,
};
use super::CliError;
use super::NutsArgs;

const LABEL: &str = "replicated conditional-mark";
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
    nuts: NutsArgs,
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
    /// Upper bound on processes.
    #[arg(long)]
    maximum_processes: usize,
    /// Upper bound on chains × draws per chain × model parameters, summed over all non-baseline fits.
    #[arg(long)]
    maximum_total_draw_parameter_work: u64,
    /// Posterior change, in standard-deviation units, considered material.
    #[arg(long)]
    materiality_standard_deviations: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let maximum_tree_depth = args.numpyro_maximum_tree_depth;
    if !(10..=14).contains(&args.pymc_maximum_tree_depth)
        || !(10..=14).contains(&maximum_tree_depth)
        || !(1..=4).contains(&args.maximum_processes)
        || args.maximum_total_draw_parameter_work == 0
        || !POSITIVE.contains(&args.materiality_standard_deviations)
    {
        return Err(CliError::Input(
            "replicated conditional-mark sensitivity controls are invalid".into(),
        ));
    }
    let model = FitArgs {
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
    };
    let baseline_request = prepare(model.clone())?;
    let baseline: FitOutput = serde_json::from_slice(&crate::input_file::read_regular_file(
        &args.pymc_result,
        MAXIMUM_RESULT_BYTES,
        "PyMC conditional-mark result is absent or oversized",
    )?)?;
    baseline_request.validate_result(&baseline)?;
    let mut scenarios = scale_scenarios(
        &model,
        &["patient_scale", "pattern_scale"],
        [("half", 0.5), ("double", 2.0)],
        |model| {
            vec![
                &mut model.hierarchy.patient_sd_prior_scale,
                &mut model.hierarchy.pattern_sd_prior_scale,
            ]
        },
    );
    // The saved PyMC result is the baseline.
    scenarios.remove(0);
    let work_per_scenario = baseline_request.draw_parameter_work();
    let total_work = total_work(
        LABEL,
        work_per_scenario,
        scenarios.len(),
        args.maximum_total_draw_parameter_work,
    )?;
    let fits = fit_scenarios(
        LABEL,
        &scenarios,
        args.maximum_processes,
        |model| prepare(model.clone()),
        |prepared| prepared.input_sha256().to_owned(),
        |prepared| {
            let (fit, replay) = numpyro_replay::execute_replicated_conditional_mark(
                &prepared,
                maximum_tree_depth,
                args.timeout_seconds,
            )?;
            let view = NumpyroResult::deserialize(&fit)?;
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
            let [group, patients, hierarchy] = shifts;
            ScenarioOutput {
                scenario,
                patient_sd_prior_scale: model.hierarchy.patient_sd_prior_scale,
                pattern_sd_prior_scale: model.hierarchy.pattern_sd_prior_scale,
                maximum_group_affinity_shift_sd: group,
                maximum_patient_affinity_shift_sd: patients,
                maximum_hierarchy_scale_shift_sd: hierarchy,
                material_prior_sensitivity: shifts
                    .iter()
                    .any(|shift| *shift >= args.materiality_standard_deviations),
                fit,
            }
        })
        .collect::<Vec<_>>();
    publish_json(
        &args.out,
        &Output {
            format: "marklab.replicated_conditional_multitype_mark_prior_sensitivity",
            version: 1,
            baseline_request_sha256: baseline.request_sha256,
            materiality_standard_deviations: args.materiality_standard_deviations,
            material_prior_sensitivity: scenarios.iter().any(|row| row.material_prior_sensitivity),
            fit_state,
            resources: Resources {
                scenario_count: scenarios.len(),
                maximum_processes: args.maximum_processes,
                per_scenario_draw_parameter_work: work_per_scenario,
                total_draw_parameter_work: total_work,
                maximum_total_draw_parameter_work: args.maximum_total_draw_parameter_work,
                timeout_seconds_per_process: args.timeout_seconds,
            },
            scenarios,
            statistical_unit: StatisticalUnit::Patient,
            assumptions: [
                "same_fixed_graphs_data_seed_likelihood_and_diagnostic_thresholds",
                "patient_and_pattern_scale_priors_vary_one_at_a_time",
                "baseline_is_the_exact_typed_pymc_result",
                "scenario_refits_use_the_independent_numpyro_implementation",
                "materiality_is_standardized_by_baseline_pymc_pseudoposterior_sd",
            ],
            finite_result_policy: "every_scenario_summary_and_diagnostic_must_be_finite",
            claim_status: ClaimStatus::ExperimentalFixedHierarchyPriorSensitivity,
        },
    )
}
