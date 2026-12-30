use std::path::PathBuf;

use marklab_bayes::cross_check::POSITIVE;
use marklab_bayes::protocol::arbitrary_window_lgcp_sensitivity::{Scenario, SensitivityResult};
use marklab_bayes::protocol::scenario_shift::{mean_shift, rms_shift, GridSummary};
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

use super::arbitrary_window_ipp::{
    ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs, ArbitraryWindowPriorArgs,
    DrawNodeWorkArgs, TotalDrawNodeWorkArgs,
};
use super::arbitrary_window_lgcp_fit::{
    execute, prepare, Arguments as FitArguments, LgcpFieldArgs, LgcpPredictionArgs,
};
use super::cross_backend::{fit_scenarios, scale_scenarios, total_work, HALF_TO_DOUBLE};
use super::publish_json;
use super::CliError;
use super::NutsArgs;

const LABEL: &str = "arbitrary-window LGCP";

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ArbitraryWindowMembershipInputArgs,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: NutsArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    #[command(flatten)]
    total_work: TotalDrawNodeWorkArgs,
    #[command(flatten)]
    prediction: LgcpPredictionArgs,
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

pub(super) fn run(arguments: Box<Arguments>) -> Result<(), CliError> {
    let material_standardized_shift = arguments.material_standardized_shift;
    if !POSITIVE.contains(&material_standardized_shift)
        || !(1..=100_000_000).contains(&arguments.total_work.maximum_total_draw_node_work)
    {
        return Err(CliError::Input(
            "arbitrary-window LGCP sensitivity threshold or work ceiling is invalid".into(),
        ));
    }
    let model = FitArguments {
        draw_work: DrawNodeWorkArgs {
            maximum_draw_node_work: arguments
                .nuts
                .completed_draws()
                .saturating_mul(arguments.limits.maximum_quadrature_nodes as u64),
        },
        inputs: arguments.inputs,
        priors: arguments.priors,
        field: arguments.field,
        nuts: arguments.nuts,
        limits: arguments.limits,
        prediction: arguments.prediction,
        timeout_seconds: arguments.timeout_seconds,
        out: PathBuf::new(),
    };
    let scenarios = scale_scenarios(
        &model,
        &["field_amplitude", "field_length_scale"],
        HALF_TO_DOUBLE,
        |model| {
            vec![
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
        |prepared| prepared.request.input.clone(),
        |prepared| execute(&prepared),
    )?;
    let baseline = &fits[0];
    let shifts = fits
        .iter()
        .map(|fit| {
            let (before, after) = (&baseline.posterior, &fit.posterior);
            [
                mean_shift(&before.intercept, &after.intercept, f64::EPSILON),
                mean_shift(&before.coefficient, &after.coefficient, f64::EPSILON),
                rms_shift(
                    &baseline.nodes,
                    &fit.nodes,
                    |node| &node.latent_effect,
                    |effect| effect.sd,
                ),
                rms_shift(
                    &baseline.nodes,
                    &fit.nodes,
                    |node| &node.expected_count,
                    |count| count.mean,
                ),
            ]
        })
        .collect::<Vec<_>>();
    let scenarios = scenarios
        .into_iter()
        .zip(fits)
        .zip(shifts)
        .map(
            |(((name, model), fit), [intercept, coefficient, latent, expected])| {
                let maximum_standardized_shift = intercept.max(coefficient).max(latent);
                Scenario {
                    name,
                    field_amplitude: model.field.field_amplitude,
                    field_length_scale_um: model.field.field_length_scale_um,
                    backend: fit.backend,
                    source_backend: fit.source_backend,
                    input: fit.input,
                    request_sha256: fit.request_sha256,
                    fit_state: fit.fit_state,
                    posterior: fit.posterior,
                    diagnostics: fit.diagnostics,
                    spatial_posterior_predictive: fit.spatial_posterior_predictive,
                    intercept_standardized_shift: intercept,
                    coefficient_standardized_shift: coefficient,
                    latent_field_rms_standardized_shift: latent,
                    expected_count_rms_relative_shift: expected,
                    maximum_standardized_shift,
                    material_change: maximum_standardized_shift >= material_standardized_shift,
                }
            },
        )
        .collect::<Vec<_>>();
    let summary = GridSummary::new(
        material_standardized_shift,
        scenarios
            .iter()
            .map(|row| (&*row.name, row.fit_state, row.maximum_standardized_shift)),
    );
    publish_json(
        &arguments.out,
        &SensitivityResult {
            format: "marklab.arbitrary_window_lgcp_sensitivity",
            version: 1,
            scenarios,
            summary,
            total_draw_node_work,
            statistical_unit: StatisticalUnit::OneObservedPointPattern,
            claim_status: ClaimStatus::ExperimentalFixedKernelSensitivity,
        },
    )
}
