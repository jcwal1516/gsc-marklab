use marklab_sbi::{smc_abc_growth_front, SmcAbcGrowthFrontSpec};

use super::cli_schema::SmcAbcGrowthFrontArgs;
use super::{growth_front_input::read_initial, publish_json, CliError};

pub(super) fn run(args: SmcAbcGrowthFrontArgs) -> Result<(), CliError> {
    let (_, spec) = read_spec(&args)?;
    let result = smc_abc_growth_front(spec).map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(&args.out, &result)
}

/// Project identity binds the exact bytes read from the growth-front file.
pub(crate) fn read_spec(
    args: &SmcAbcGrowthFrontArgs,
) -> Result<(Vec<u8>, SmcAbcGrowthFrontSpec), CliError> {
    let (bytes, initial) = read_initial(
        &args.input,
        "SMC-ABC input must be a regular file within 16 MiB",
    )?;
    let spec = SmcAbcGrowthFrontSpec {
        initial,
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
