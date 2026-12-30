use super::arbitrary_window_ipp::{DrawNodeWorkArgs, TotalDrawNodeWorkArgs};
use std::path::PathBuf;

use marklab_bayes::cross_check::POSITIVE;
use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_sensitivity::{
    standardized_shifts, Scenario, SensitivityResult,
};
use marklab_bayes::protocol::scenario_shift::GridSummary;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::cross_backend::{fit_scenarios, scale_scenarios, total_work, HALF_TO_DOUBLE};
use super::publish_json;
use super::replicated_arbitrary_window_lgcp_fit::{
    execute, prepare, Arguments as FitArguments, ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs,
    ReplicatedWindowPriorArgs,
};
use super::CliError;
use super::NutsArgs;

const LABEL: &str = "replicated LGCP";

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ReplicatedLgcpInputArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: NutsArgs,
    #[command(flatten)]
    limits: ReplicatedLgcpLimitArgs,
    #[command(flatten)]
    total_work: TotalDrawNodeWorkArgs,
    /// Smallest standardized posterior change considered material.
    #[arg(long)]
    material_standardized_shift: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Arguments) -> Result<(), CliError> {
    let material_standardized_shift = arguments.material_standardized_shift;
    if !POSITIVE.contains(&material_standardized_shift)
        || !(1..=1_000_000_000).contains(&arguments.total_work.maximum_total_draw_node_work)
    {
        return Err(CliError::Input(
            "replicated LGCP sensitivity controls are invalid".into(),
        ));
    }
    let model = FitArguments {
        draw_work: DrawNodeWorkArgs {
            maximum_draw_node_work: arguments
                .nuts
                .completed_draws()
                .saturating_mul(arguments.limits.maximum_total_nodes as u64),
        },
        inputs: arguments.inputs,
        priors: arguments.priors,
        field: arguments.field,
        nuts: arguments.nuts,
        limits: arguments.limits,
        timeout_seconds: arguments.timeout_seconds,
        out: PathBuf::new(),
    };
    let scenarios = scale_scenarios(
        &model,
        &[
            "patient_sd_prior",
            "pattern_sd_prior",
            "field_amplitude",
            "field_length_scale",
        ],
        HALF_TO_DOUBLE,
        |model| {
            vec![
                &mut model.priors.patient_sd_prior_scale,
                &mut model.priors.pattern_sd_prior_scale,
                &mut model.field.field_amplitude,
                &mut model.field.field_length_scale_um,
            ]
        },
    );
    let total_draw_node_work = total_work(
        LABEL,
        model.draw_work.maximum_draw_node_work,
        scenarios.len(),
        arguments.total_work.maximum_total_draw_node_work,
    )?;
    let fits = fit_scenarios(
        LABEL,
        &scenarios,
        1,
        |model| prepare(model.clone()),
        |prepared| prepared.request.input_sha256.clone(),
        |prepared| execute(&prepared),
    )?;
    let shifts = fits
        .iter()
        .map(|fit| standardized_shifts(&fits[0], fit))
        .collect::<Vec<_>>();
    let scenarios = scenarios
        .into_iter()
        .zip(fits)
        .zip(shifts)
        .map(|(((name, model), fit), shifts)| {
            let maximum_standardized_shift = shifts.into_iter().fold(0.0, f64::max);
            let [intercept, group, covariate, patient_sd, pattern_sd, patients, patterns] = shifts;
            Scenario {
                name,
                patient_sd_prior_scale: model.priors.patient_sd_prior_scale,
                pattern_sd_prior_scale: model.priors.pattern_sd_prior_scale,
                field_amplitude: model.field.field_amplitude,
                field_length_scale_um: model.field.field_length_scale_um,
                fit,
                intercept_standardized_shift: intercept,
                group_effect_standardized_shift: group,
                covariate_effect_standardized_shift: covariate,
                patient_sd_standardized_shift: patient_sd,
                pattern_sd_standardized_shift: pattern_sd,
                patient_effect_rms_standardized_shift: patients,
                pattern_effect_rms_standardized_shift: patterns,
                maximum_standardized_shift,
                material_change: maximum_standardized_shift >= material_standardized_shift,
            }
        })
        .collect::<Vec<_>>();
    let summary = GridSummary::new(
        material_standardized_shift,
        scenarios.iter().map(|row| {
            (
                &*row.name,
                row.fit.fit_state,
                row.maximum_standardized_shift,
            )
        }),
    );
    publish_json(
        &arguments.out,
        &SensitivityResult {
            format: "marklab.replicated_arbitrary_window_lgcp_sensitivity",
            version: 1,
            scenarios,
            summary,
            total_draw_node_work,
            statistical_unit: StatisticalUnit::Patient,
            assumptions: [
                "fixed_prespecified_half_and_double_scale_grid",
                "same_patients_patterns_windows_and_sampling_seed_in_every_scenario",
                "patients_not_patterns_nodes_or_cells_are_population_replicates",
            ],
            finite_result_policy: "all_scenarios_must_be_finite_and_diagnostically_complete",
            claim_status: ClaimStatus::ExperimentalHierarchyAndKernelSensitivity,
        },
    )
}
