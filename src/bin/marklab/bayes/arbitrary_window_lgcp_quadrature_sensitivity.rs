pub(crate) use marklab_bayes::protocol::arbitrary_window_lgcp_quadrature_sensitivity::{
    Resolution, SensitivityResult,
};

use std::path::PathBuf;

use marklab_bayes::FitState;

use super::arbitrary_window_ipp::{
    ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_lgcp_fit;
use super::arbitrary_window_lgcp_fit::{LgcpFieldArgs, LgcpPredictionArgs};
use super::publish_json;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    events: PathBuf,
    /// Observation-window geometry used for spatial integration or edge correction.
    #[arg(long)]
    window: PathBuf,
    /// Coarse version of: table binding observed events to their declared components or quadrature cells.
    #[arg(long)]
    coarse_event_membership: PathBuf,
    /// Coarse version of: quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    coarse_quadrature: PathBuf,
    /// Intermediate version of: table binding observed events to their declared components or quadrature cells.
    #[arg(long)]
    intermediate_event_membership: PathBuf,
    /// Intermediate version of: quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    intermediate_quadrature: PathBuf,
    /// Baseline version of: table binding observed events to their declared components or quadrature cells.
    #[arg(long)]
    baseline_event_membership: PathBuf,
    /// Baseline version of: quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    baseline_quadrature: PathBuf,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    /// Upper bound on total draw node work.
    #[arg(long)]
    maximum_total_draw_node_work: u64,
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
    if !arguments.material_standardized_shift.is_finite()
        || arguments.material_standardized_shift <= 0.0
        || arguments.maximum_total_draw_node_work == 0
        || arguments.maximum_total_draw_node_work > 100_000_000
    {
        return Err(CliError::Input(
            "arbitrary-window LGCP quadrature sensitivity controls are invalid".into(),
        ));
    }
    let definitions = [
        (
            "coarse",
            arguments.coarse_event_membership,
            arguments.coarse_quadrature,
        ),
        (
            "intermediate",
            arguments.intermediate_event_membership,
            arguments.intermediate_quadrature,
        ),
        (
            "baseline",
            arguments.baseline_event_membership,
            arguments.baseline_quadrature,
        ),
    ];
    let mut prepared = Vec::with_capacity(definitions.len());
    for (name, membership, quadrature) in definitions {
        prepared.push((
            name,
            arbitrary_window_lgcp_fit::prepare(crate::bayes::ArbitraryWindowLgcpFitArgs {
                inputs: ArbitraryWindowMembershipInputArgs {
                    events: arguments.events.clone(),
                    event_membership: membership,
                    quadrature,
                    window: arguments.window.clone(),
                },
                priors: arguments.priors.clone(),
                field: arguments.field.clone(),
                nuts: arguments.nuts.clone(),
                limits: arguments.limits.clone(),
                maximum_draw_node_work: arguments.maximum_total_draw_node_work,
                prediction: arguments.prediction.clone(),
                timeout_seconds: arguments.timeout_seconds,
                out: std::path::PathBuf::new(),
            })?,
        ));
    }
    let first = &prepared[0].1.request.input;
    if prepared.iter().any(|(_, prepared)| {
        prepared.request.input.events_digest != first.events_digest
            || prepared.request.input.window_logical_digest != first.window_logical_digest
    }) {
        return Err(CliError::Input(
            "LGCP quadrature sensitivity events or exact window changed across resolutions".into(),
        ));
    }
    let completed_draws = u64::from(arguments.nuts.chains) * u64::from(arguments.nuts.draws);
    let total_draw_node_work = prepared.iter().try_fold(0_u64, |work, (_, prepared)| {
        work.checked_add(completed_draws * prepared.request.nodes.len() as u64)
    });
    let total_draw_node_work = total_draw_node_work
        .ok_or_else(|| CliError::Input("LGCP quadrature work overflows".into()))?;
    if total_draw_node_work > arguments.maximum_total_draw_node_work {
        return Err(CliError::Input(format!(
            "LGCP quadrature work exceeds maximum: {total_draw_node_work} > {}",
            arguments.maximum_total_draw_node_work
        )));
    }
    let mut fits = Vec::with_capacity(prepared.len());
    for (name, prepared) in &prepared {
        fits.push((*name, arbitrary_window_lgcp_fit::execute(prepared)?));
    }
    let baseline = &fits[2].1;
    let baseline_intercept = baseline.posterior.intercept.mean;
    let baseline_intercept_sd = baseline.posterior.intercept.sd.max(f64::EPSILON);
    let baseline_coefficient = baseline.posterior.coefficient.mean;
    let baseline_coefficient_sd = baseline.posterior.coefficient.sd.max(f64::EPSILON);
    let baseline_total = baseline
        .nodes
        .iter()
        .map(|node| node.expected_count.mean)
        .sum::<f64>();
    let resolutions = fits
        .into_iter()
        .map(|(name, fit)| {
            let intercept_shift =
                (fit.posterior.intercept.mean - baseline_intercept).abs() / baseline_intercept_sd;
            let coefficient_shift = (fit.posterior.coefficient.mean - baseline_coefficient).abs()
                / baseline_coefficient_sd;
            let total = fit
                .nodes
                .iter()
                .map(|node| node.expected_count.mean)
                .sum::<f64>();
            Resolution {
                name: name.into(),
                quadrature_node_count: fit.nodes.len(),
                backend: fit.backend,
                source_backend: fit.source_backend,
                input: fit.input,
                request_sha256: fit.request_sha256,
                fit_state: fit.fit_state,
                posterior: fit.posterior,
                diagnostics: fit.diagnostics,
                spatial_posterior_predictive: fit.spatial_posterior_predictive,
                total_expected_count_mean: total,
                intercept_standardized_shift: intercept_shift,
                coefficient_standardized_shift: coefficient_shift,
                total_count_relative_shift: (total - baseline_total).abs() / baseline_total,
                maximum_standardized_shift: intercept_shift.max(coefficient_shift),
            }
        })
        .collect::<Vec<_>>();
    let all_fits_complete = resolutions
        .iter()
        .all(|resolution| resolution.fit_state == FitState::Complete);
    let maximum_standardized_shift = resolutions
        .iter()
        .map(|resolution| resolution.maximum_standardized_shift)
        .fold(0.0_f64, f64::max);
    publish_json(
        &arguments.out,
        &SensitivityResult {
            format: "marklab.arbitrary_window_lgcp_quadrature_sensitivity".into(),
            version: 1,
            resolutions,
            all_fits_complete,
            maximum_standardized_shift,
            material_standardized_shift: arguments.material_standardized_shift,
            material_change: maximum_standardized_shift >= arguments.material_standardized_shift,
            total_draw_node_work,
            statistical_unit: StatisticalUnit::OneObservedPointPattern,
            claim_status: ClaimStatus::ExperimentalQuadratureSensitivity,
        },
    )
}
