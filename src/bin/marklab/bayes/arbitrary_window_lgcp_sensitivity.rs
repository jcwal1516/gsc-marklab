pub(crate) use marklab_bayes::protocol::arbitrary_window_lgcp_sensitivity::{
    rms_difference, Scenario, SensitivityResult,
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
    #[command(flatten)]
    inputs: ArbitraryWindowMembershipInputArgs,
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
            "arbitrary-window LGCP sensitivity threshold or work ceiling is invalid".into(),
        ));
    }
    let definitions = [
        (
            "baseline",
            arguments.field.field_amplitude,
            arguments.field.field_length_scale_um,
        ),
        (
            "field_amplitude_lower",
            arguments.field.field_amplitude * 0.5,
            arguments.field.field_length_scale_um,
        ),
        (
            "field_amplitude_upper",
            arguments.field.field_amplitude * 2.0,
            arguments.field.field_length_scale_um,
        ),
        (
            "field_length_scale_lower",
            arguments.field.field_amplitude,
            arguments.field.field_length_scale_um * 0.5,
        ),
        (
            "field_length_scale_upper",
            arguments.field.field_amplitude,
            arguments.field.field_length_scale_um * 2.0,
        ),
    ];
    let per_fit_work = u64::from(arguments.nuts.chains)
        .checked_mul(u64::from(arguments.nuts.draws))
        .and_then(|draws| draws.checked_mul(arguments.limits.maximum_quadrature_nodes as u64))
        .ok_or_else(|| CliError::Input("LGCP sensitivity work overflows".into()))?;
    let total_draw_node_work = per_fit_work
        .checked_mul(definitions.len() as u64)
        .ok_or_else(|| CliError::Input("LGCP sensitivity total work overflows".into()))?;
    if total_draw_node_work > arguments.maximum_total_draw_node_work {
        return Err(CliError::Input(format!(
            "LGCP sensitivity draw-node work exceeds maximum: {total_draw_node_work} > {}",
            arguments.maximum_total_draw_node_work
        )));
    }
    let mut fits = Vec::with_capacity(definitions.len());
    for (name, amplitude, length_scale) in definitions {
        let prepared =
            arbitrary_window_lgcp_fit::prepare(crate::bayes::ArbitraryWindowLgcpFitArgs {
                inputs: arguments.inputs.clone(),
                priors: arguments.priors.clone(),
                field: LgcpFieldArgs {
                    field_amplitude: amplitude,
                    field_length_scale_um: length_scale,
                    jitter: arguments.field.jitter,
                },
                nuts: arguments.nuts.clone(),
                limits: arguments.limits.clone(),
                maximum_draw_node_work: per_fit_work,
                prediction: arguments.prediction.clone(),
                timeout_seconds: arguments.timeout_seconds,
                out: std::path::PathBuf::new(),
            })?;
        fits.push((
            name,
            amplitude,
            length_scale,
            arbitrary_window_lgcp_fit::execute(&prepared)?,
        ));
    }
    let baseline = &fits[0].3;
    if fits
        .iter()
        .any(|(_, _, _, fit)| fit.input != baseline.input)
    {
        return Err(CliError::Input(
            "arbitrary-window LGCP inputs changed across sensitivity scenarios".into(),
        ));
    }
    let baseline_intercept = baseline.posterior.intercept.mean;
    let baseline_intercept_sd = baseline.posterior.intercept.sd.max(f64::EPSILON);
    let baseline_coefficient = baseline.posterior.coefficient.mean;
    let baseline_coefficient_sd = baseline.posterior.coefficient.sd.max(f64::EPSILON);
    let baseline_latent = baseline
        .nodes
        .iter()
        .map(|node| node.latent_effect.mean)
        .collect::<Vec<_>>();
    let baseline_latent_scale = (baseline
        .nodes
        .iter()
        .map(|node| node.latent_effect.sd.powi(2))
        .sum::<f64>()
        / baseline.nodes.len() as f64)
        .sqrt()
        .max(f64::EPSILON);
    let baseline_expected = baseline
        .nodes
        .iter()
        .map(|node| node.expected_count.mean)
        .collect::<Vec<_>>();
    let baseline_expected_scale = (baseline_expected
        .iter()
        .map(|value| value.powi(2))
        .sum::<f64>()
        / baseline_expected.len() as f64)
        .sqrt()
        .max(f64::EPSILON);
    let scenarios = fits
        .into_iter()
        .map(|(name, amplitude, length_scale, fit)| {
            let intercept_shift =
                (fit.posterior.intercept.mean - baseline_intercept).abs() / baseline_intercept_sd;
            let coefficient_shift = (fit.posterior.coefficient.mean - baseline_coefficient).abs()
                / baseline_coefficient_sd;
            let latent_shift = rms_difference(
                fit.nodes.iter().map(|node| node.latent_effect.mean),
                baseline_latent.iter().copied(),
            ) / baseline_latent_scale;
            let expected_shift = rms_difference(
                fit.nodes.iter().map(|node| node.expected_count.mean),
                baseline_expected.iter().copied(),
            ) / baseline_expected_scale;
            let maximum_shift = intercept_shift.max(coefficient_shift).max(latent_shift);
            Scenario {
                name: name.into(),
                field_amplitude: amplitude,
                field_length_scale_um: length_scale,
                backend: fit.backend,
                source_backend: fit.source_backend,
                input: fit.input,
                request_sha256: fit.request_sha256,
                fit_state: fit.fit_state,
                posterior: fit.posterior,
                diagnostics: fit.diagnostics,
                spatial_posterior_predictive: fit.spatial_posterior_predictive,
                intercept_standardized_shift: intercept_shift,
                coefficient_standardized_shift: coefficient_shift,
                latent_field_rms_standardized_shift: latent_shift,
                expected_count_rms_relative_shift: expected_shift,
                maximum_standardized_shift: maximum_shift,
                material_change: name != "baseline"
                    && maximum_shift >= arguments.material_standardized_shift,
            }
        })
        .collect::<Vec<_>>();
    let all_fits_complete = scenarios
        .iter()
        .all(|scenario| scenario.fit_state == FitState::Complete);
    let maximum_standardized_shift = scenarios
        .iter()
        .map(|scenario| scenario.maximum_standardized_shift)
        .fold(0.0_f64, f64::max);
    let material_scenarios = scenarios
        .iter()
        .filter(|scenario| scenario.material_change)
        .map(|scenario| scenario.name.clone())
        .collect();
    publish_json(
        &arguments.out,
        &SensitivityResult {
            format: "marklab.arbitrary_window_lgcp_sensitivity".into(),
            version: 1,
            scenarios,
            all_fits_complete,
            maximum_standardized_shift,
            material_standardized_shift: arguments.material_standardized_shift,
            material_scenarios,
            total_draw_node_work,
            statistical_unit: StatisticalUnit::OneObservedPointPattern,
            claim_status: ClaimStatus::ExperimentalFixedKernelSensitivity,
        },
    )
}
