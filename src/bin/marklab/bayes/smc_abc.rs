use marklab_sbi::{smc_abc_growth_front, SmcAbcGrowthFrontSpec};
use marklab_simulation::GrowthFrontInitialPoint;
use serde::Deserialize;

use super::cli_schema::SmcAbcGrowthFrontArgs;
use super::{publish_json, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    initial: Vec<InitialPoint>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InitialPoint {
    position_um: f64,
    density: f64,
}

pub(super) fn run(args: SmcAbcGrowthFrontArgs) -> Result<(), CliError> {
    let (_, spec) = read_spec(&args)?;
    let result = smc_abc_growth_front(spec).map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(&args.out, &result)
}

/// Read the initial growth front at `args.input` and build the analysis request of
/// `bayes smc-abc-growth-front` and `project smc-abc-growth-front`; the bytes read are returned
/// for the project's source identity.
pub(crate) fn read_spec(
    args: &SmcAbcGrowthFrontArgs,
) -> Result<(Vec<u8>, SmcAbcGrowthFrontSpec), CliError> {
    let bytes = super::read_input(
        &args.input,
        "SMC-ABC input must be a regular file within 16 MiB",
    )?;
    let input: Input = serde_json::from_slice(&bytes)?;
    let spec = SmcAbcGrowthFrontSpec {
        initial: input
            .initial
            .into_iter()
            .map(|row| GrowthFrontInitialPoint {
                position_um: row.position_um,
                density: row.density,
            })
            .collect(),
        diffusion_um2_per_time: args.diffusion_um2_per_time,
        carrying_capacity: args.carrying_capacity,
        final_time: args.final_time,
        time_step: args.time_step,
        front_threshold_fraction: args.front_threshold_fraction,
        observed_final_mass: args.observed_final_mass,
        mass_scale: args.mass_scale,
        growth_rate_prior_min: args.growth_rate_prior_min,
        growth_rate_prior_max: args.growth_rate_prior_max,
        epsilon_schedule: args.epsilon_schedule.clone(),
        particles: args.particles,
        maximum_proposals_per_stage: args.maximum_proposals_per_stage,
        maximum_cell_steps_per_proposal: args.maximum_cell_steps_per_proposal,
        seed: args.seed,
    };
    Ok((bytes, spec))
}
