use std::path::PathBuf;

use marklab_bayes::cross_check::POSITIVE;
use marklab_bayes::protocol::conditional_multitype_mark_sensitivity::{Output, Scenario};
use marklab_bayes::protocol::scenario_shift::{grid_fit_state, maximum_shift, mean_shift};
use marklab_bayes::{FitState, SensitivityStatus};
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

use super::conditional_multitype_mark::{
    execute_prepared, prepare, Args as FitArgs, ConditionalMarkLimitArgs, ConditionalMarkModelArgs,
    Output as FitOutput,
};
use super::cross_backend::{fit_scenarios, scale_scenarios, total_work, HALF_TO_DOUBLE};
use super::publish_json;
use super::CliError;
use super::NutsArgs;

const LABEL: &str = "conditional multitype";
const MINIMUM_SD: f64 = 1e-12;

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// Exact CSV header point_id,x_um,y_um,type_id or all 12 CellViT columns (type from histologic_compartment).
    #[arg(long)]
    input: PathBuf,
    #[command(flatten)]
    model: ConditionalMarkModelArgs,
    #[command(flatten)]
    nuts: NutsArgs,
    #[command(flatten)]
    limits: ConditionalMarkLimitArgs,
    /// Upper bound on chains × draws per chain × model parameters, summed over all fits.
    #[arg(long)]
    maximum_total_draw_parameter_work: u64,
    /// Upper bound on working bytes.
    #[arg(long)]
    maximum_working_bytes: usize,
    /// Upper bound on tree depth.
    #[arg(long)]
    maximum_tree_depth: u32,
    /// Posterior change, in standard-deviation units, considered material.
    #[arg(long)]
    materiality_threshold_sd: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let materiality_threshold_sd = args.materiality_threshold_sd;
    if !POSITIVE.contains(&materiality_threshold_sd) {
        return Err(CliError::Input(
            "conditional multitype sensitivity threshold is invalid".into(),
        ));
    }
    // The fit refuses fewer than 3 or more than 8 types.
    let types = args.limits.maximum_types.clamp(3, 8) as u64;
    let parameters = types - 1 + types * (types + 1) / 2 - 1;
    let work_per_fit = args.nuts.completed_draws().saturating_mul(parameters);
    let model = FitArgs {
        input: args.input,
        model: args.model,
        nuts: args.nuts,
        limits: args.limits,
        maximum_working_bytes: args.maximum_working_bytes,
        maximum_tree_depth: args.maximum_tree_depth,
        timeout_seconds: args.timeout_seconds,
        out: PathBuf::new(),
    };
    let scenarios = scale_scenarios(
        &model,
        &["intercept_sd", "interaction_sd"],
        HALF_TO_DOUBLE,
        |model| {
            vec![
                &mut model.model.intercept_prior_sd,
                &mut model.model.interaction_prior_sd,
            ]
        },
    );
    total_work(
        LABEL,
        work_per_fit,
        scenarios.len(),
        args.maximum_total_draw_parameter_work,
    )?;
    let fits = fit_scenarios(
        LABEL,
        &scenarios,
        1,
        |model| prepare(model.clone()),
        |prepared| prepared.input_sha256().to_owned(),
        |prepared| execute_prepared(&prepared),
    )?;
    let shifts = fits
        .iter()
        .map(|fit| standardized_shifts(&fits[0], fit))
        .collect::<Result<Vec<_>, _>>()?;
    let mut fit_state = grid_fit_state(fits.iter().map(|fit| fit.fit_state));
    if !shifts.iter().flatten().all(|shift| shift.is_finite()) {
        fit_state = FitState::Nonconverged;
    }
    let scenarios = scenarios
        .into_iter()
        .zip(fits)
        .zip(shifts)
        .map(
            |(((scenario, model), result), [affinity, log_score])| Scenario {
                scenario,
                intercept_prior_sd: model.model.intercept_prior_sd,
                interaction_prior_sd: model.model.interaction_prior_sd,
                maximum_affinity_shift_sd: affinity,
                composite_log_score_shift_sd: log_score,
                material: affinity.max(log_score) > materiality_threshold_sd,
                result,
            },
        )
        .collect::<Vec<_>>();
    let sensitivity_status = if fit_state != FitState::Complete {
        SensitivityStatus::DiagnosticOnlyNonconverged
    } else if scenarios.iter().any(|row| row.material) {
        SensitivityStatus::MaterialPriorSensitivity
    } else {
        SensitivityStatus::StableBelowDeclaredThreshold
    };
    publish_json(
        &args.out,
        &Output {
            format: "marklab.conditional_multitype_mark_prior_sensitivity",
            version: 1,
            baseline_scenario: "baseline",
            materiality_threshold_sd,
            maximum_total_draw_parameter_work: args.maximum_total_draw_parameter_work,
            scenarios,
            fit_state,
            sensitivity_status,
            statistical_unit: StatisticalUnit::OneFixedLocationPattern,
            assumptions: [
                "fixed_half_base_double_one_at_a_time_prior_grid",
                "same_graph_seed_sampling_and_diagnostic_thresholds",
                "posterior_sd_standardization_uses_baseline_pseudoposterior",
                "one_pattern_does_not_support_patient_population_inference",
            ],
            finite_result_policy: "retain_every_scenario_and_require_finite_complete_fits",
            claim_status: ClaimStatus::ExperimentalPriorSensitivity,
        },
    )
}

/// Largest affinity shift and shift of the composite log score.
fn standardized_shifts(baseline: &FitOutput, fit: &FitOutput) -> Result<[f64; 2], CliError> {
    let (before, after) = (
        &baseline.pair_affinity_contrasts,
        &fit.pair_affinity_contrasts,
    );
    if !before
        .iter()
        .map(|row| (&row.type_a, &row.type_b))
        .eq(after.iter().map(|row| (&row.type_a, &row.type_b)))
    {
        return Err(CliError::Backend(
            "conditional multitype sensitivity type pairs differ".into(),
        ));
    }
    Ok([
        maximum_shift(before, after, MINIMUM_SD, |row| &row.contrast),
        mean_shift(
            &baseline.comparison.spatial_composite_log_score,
            &fit.comparison.spatial_composite_log_score,
            MINIMUM_SD,
        ),
    ])
}
