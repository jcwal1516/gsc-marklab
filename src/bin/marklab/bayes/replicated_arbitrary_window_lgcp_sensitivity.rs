pub(crate) use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_sensitivity::{
    scenario, standardized_shifts, ScenarioPriors, SensitivityResult,
};

use std::path::PathBuf;

use marklab_bayes::FitState;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::cross_backend;
use super::publish_json;
use super::replicated_arbitrary_window_lgcp_fit;
use super::replicated_arbitrary_window_lgcp_fit::{
    ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ReplicatedLgcpInputArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ReplicatedLgcpLimitArgs,
    /// Ceiling on chains × draws × maximum total nodes across scenarios (1–1,000,000,000).
    #[arg(long)]
    maximum_total_draw_node_work: u64,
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
    if !arguments.material_standardized_shift.is_finite()
        || arguments.material_standardized_shift <= 0.0
        || arguments.maximum_total_draw_node_work == 0
        || arguments.maximum_total_draw_node_work > 1_000_000_000
    {
        return Err(CliError::Input(
            "replicated LGCP sensitivity controls are invalid".into(),
        ));
    }
    let definitions = cross_backend::scale_scenarios(
        [
            "patient_sd_prior",
            "pattern_sd_prior",
            "field_amplitude",
            "field_length_scale",
        ],
        [
            arguments.priors.patient_sd_prior_scale,
            arguments.priors.pattern_sd_prior_scale,
            arguments.field.field_amplitude,
            arguments.field.field_length_scale_um,
        ],
        0.5,
        2.0,
    );
    let per_fit_work = u64::from(arguments.nuts.chains)
        .checked_mul(u64::from(arguments.nuts.draws))
        .and_then(|draws| draws.checked_mul(arguments.limits.maximum_total_nodes as u64))
        .ok_or_else(|| CliError::Input("replicated LGCP sensitivity work overflows".into()))?;
    let total_draw_node_work = per_fit_work
        .checked_mul(definitions.len() as u64)
        .ok_or_else(|| {
            CliError::Input("replicated LGCP total sensitivity work overflows".into())
        })?;
    if total_draw_node_work > arguments.maximum_total_draw_node_work {
        return Err(CliError::Input(format!(
            "replicated LGCP sensitivity work exceeds maximum: {total_draw_node_work} > {}",
            arguments.maximum_total_draw_node_work
        )));
    }
    let mut fits = Vec::with_capacity(definitions.len());
    for (name, [patient_scale, pattern_scale, amplitude, length]) in definitions {
        let prepared = replicated_arbitrary_window_lgcp_fit::prepare(
            crate::bayes::ReplicatedArbitraryWindowLgcpFitArgs {
                inputs: arguments.inputs.clone(),
                priors: ReplicatedWindowPriorArgs {
                    intercept_prior_mean: arguments.priors.intercept_prior_mean,
                    intercept_prior_sd: arguments.priors.intercept_prior_sd,
                    group_effect_prior_sd: arguments.priors.group_effect_prior_sd,
                    covariate_effect_prior_sd: arguments.priors.covariate_effect_prior_sd,
                    patient_sd_prior_scale: patient_scale,
                    pattern_sd_prior_scale: pattern_scale,
                },
                field: LgcpFieldArgs {
                    field_amplitude: amplitude,
                    field_length_scale_um: length,
                    jitter: arguments.field.jitter,
                },
                nuts: arguments.nuts.clone(),
                limits: arguments.limits.clone(),
                maximum_draw_node_work: per_fit_work,
                timeout_seconds: arguments.timeout_seconds,
                out: std::path::PathBuf::new(),
            },
        )?;
        fits.push((
            name,
            patient_scale,
            pattern_scale,
            amplitude,
            length,
            replicated_arbitrary_window_lgcp_fit::execute(&prepared)?,
        ));
    }
    let baseline = &fits[0].5;
    if fits
        .iter()
        .any(|fit| fit.5.input_sha256 != baseline.input_sha256)
    {
        return Err(CliError::Input(
            "replicated LGCP input changed across sensitivity scenarios".into(),
        ));
    }
    let shifts = fits
        .iter()
        .map(|fit| standardized_shifts(&fit.5, baseline))
        .collect::<Vec<_>>();
    let scenarios = fits
        .into_iter()
        .zip(shifts)
        .map(
            |((name, patient_scale, pattern_scale, amplitude, length, fit), shifts)| {
                scenario(
                    &name,
                    ScenarioPriors {
                        patient_sd_prior_scale: patient_scale,
                        pattern_sd_prior_scale: pattern_scale,
                        field_amplitude: amplitude,
                        field_length_scale_um: length,
                    },
                    fit,
                    shifts,
                    arguments.material_standardized_shift,
                )
            },
        )
        .collect::<Vec<_>>();
    let all_fits_complete = scenarios
        .iter()
        .all(|scenario| scenario.fit.fit_state == FitState::Complete);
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
            format: "marklab.replicated_arbitrary_window_lgcp_sensitivity".into(),
            version: 1,
            scenarios,
            all_fits_complete,
            maximum_standardized_shift,
            material_standardized_shift: arguments.material_standardized_shift,
            material_scenarios,
            total_draw_node_work,
            statistical_unit: StatisticalUnit::Patient,
            assumptions: vec![
                "fixed_prespecified_half_and_double_scale_grid".into(),
                "same_patients_patterns_windows_and_sampling_seed_in_every_scenario".into(),
                "patients_not_patterns_nodes_or_cells_are_population_replicates".into(),
            ],
            finite_result_policy: "all_scenarios_must_be_finite_and_diagnostically_complete".into(),
            claim_status: ClaimStatus::ExperimentalHierarchyAndKernelSensitivity,
        },
    )
}
