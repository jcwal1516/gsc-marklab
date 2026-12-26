use marklab_sbi::{rejection_abc_growth_front, RejectionAbcGrowthFrontSpec};

use super::cli_schema::RejectionAbcGrowthFrontArgs;
use super::{growth_front_input::read_initial, publish_json, CliError};

pub(super) fn run(args: RejectionAbcGrowthFrontArgs) -> Result<(), CliError> {
    let RejectionAbcGrowthFrontArgs {
        input,
        diffusion_um2_per_time,
        carrying_capacity,
        final_time,
        time_step,
        front_threshold_fraction,
        observed_final_mass,
        mass_scale,
        growth_rate_prior_min,
        growth_rate_prior_max,
        epsilon,
        accepted_draws,
        maximum_proposals,
        maximum_cell_steps_per_proposal,
        seed,
        out,
    } = args;
    let input_path = input;
    let output_path = out;
    let (_, initial) = read_initial(
        &input_path,
        "rejection-ABC input must be a regular file within 16 MiB",
    )?;
    let result = rejection_abc_growth_front(RejectionAbcGrowthFrontSpec {
        initial,
        diffusion_um2_per_time,
        carrying_capacity,
        final_time,
        time_step,
        front_threshold_fraction,
        observed_final_mass,
        mass_scale,
        growth_rate_prior_min,
        growth_rate_prior_max,
        epsilon,
        accepted_draws,
        maximum_proposals,
        maximum_cell_steps_per_proposal,
        seed,
    })
    .map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(&output_path, &result)
}
