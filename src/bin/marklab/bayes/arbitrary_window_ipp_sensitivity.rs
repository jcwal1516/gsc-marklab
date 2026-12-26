use std::path::PathBuf;

use marklab_bayes::cross_check::POSITIVE;
use marklab_bayes::protocol::arbitrary_window_ipp_sensitivity::{
    standardized, SensitivityResult, SensitivityScenario,
};
use marklab_bayes::protocol::scenario_shift::GridSummary;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

use super::arbitrary_window_ipp::{
    ArbitraryWindowInputArgs, ArbitraryWindowLimitArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_ipp_fit::{execute, prepare, Parameters};
use super::cross_backend::{fit_scenarios, scale_scenarios, total_work, HALF_TO_DOUBLE};
use super::publish_json;
use super::CliError;
use super::PosteriorSamplingArgs;

const LABEL: &str = "arbitrary-window IPP";

#[derive(Debug, clap::Args)]
pub(crate) struct SensitivityArguments {
    #[command(flatten)]
    inputs: ArbitraryWindowInputArgs,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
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

pub(super) fn run(arguments: SensitivityArguments) -> Result<(), CliError> {
    let material_standardized_shift = arguments.material_standardized_shift;
    if ![
        arguments.priors.intercept_prior_sd,
        arguments.priors.coefficient_prior_sd,
        material_standardized_shift,
    ]
    .iter()
    .all(|value| POSITIVE.contains(value))
    {
        return Err(CliError::Input(
            "arbitrary-window IPP sensitivity scales and threshold must be positive and finite"
                .into(),
        ));
    }
    let model = Parameters::from_groups(
        arguments.inputs,
        arguments.priors,
        arguments.nuts.spec(),
        &arguments.limits,
        arguments.maximum_draw_node_work,
        arguments.timeout_seconds,
    );
    let scenarios = scale_scenarios(
        &model,
        &["intercept_sd", "coefficient_sd"],
        HALF_TO_DOUBLE,
        |model| {
            vec![
                &mut model.intercept_prior_sd,
                &mut model.coefficient_prior_sd,
            ]
        },
    );
    let fit_count = scenarios.len();
    let total_draw_node_work =
        total_work(LABEL, model.maximum_draw_node_work, fit_count, 100_000_000)?;
    let fits = fit_scenarios(
        LABEL,
        &scenarios,
        1,
        |model| prepare(model.clone()),
        |prepared| prepared.input_identity.clone(),
        |prepared| execute(&prepared),
    )?;
    let baseline = &fits[0].posterior;
    let shifts = fits
        .iter()
        .map(|fit| {
            [
                (&baseline.intercept, &fit.posterior.intercept),
                (&baseline.coefficient, &fit.posterior.coefficient),
            ]
            .map(|(before, after)| standardized(after, before.mean, before.sd))
        })
        .collect::<Vec<_>>();
    let scenarios = scenarios
        .into_iter()
        .zip(fits)
        .zip(shifts)
        .map(|(((name, model), fit), [intercept, coefficient])| {
            let maximum_standardized_shift = intercept.max(coefficient);
            SensitivityScenario {
                name,
                intercept_prior_sd: model.intercept_prior_sd,
                coefficient_prior_sd: model.coefficient_prior_sd,
                backend: fit.backend,
                input: fit.input,
                request_sha256: fit.request_sha256,
                sampling: fit.sampling,
                fit_state: fit.fit_state,
                posterior: fit.posterior,
                diagnostics: fit.diagnostics,
                total_expected_count_mean: fit.posterior_predictive.total_expected_count_mean,
                intercept_standardized_shift: intercept,
                coefficient_standardized_shift: coefficient,
                maximum_standardized_shift,
                material_change: maximum_standardized_shift >= material_standardized_shift,
            }
        })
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
            format: "marklab.arbitrary_window_ipp_prior_sensitivity",
            version: 1,
            scenarios,
            all_fits_complete: summary.all_fits_complete,
            material_standardized_shift,
            material_scenarios: summary.material_scenarios,
            fit_count,
            total_draw_node_work,
            statistical_unit: StatisticalUnit::OneObservedPointPattern,
            claim_status: ClaimStatus::ExperimentalPriorScaleSensitivity,
        },
    )
}
