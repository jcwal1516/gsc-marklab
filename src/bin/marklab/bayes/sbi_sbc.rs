use marklab_sbi::{growth_front_rejection_abc_sbc, GrowthFrontRejectionAbcSbcSpec};

use super::cli_schema::GrowthFrontRejectionAbcSbcArgs;
use super::{growth_front_input::read_initial, publish_json, CliError};

pub(super) fn run(args: GrowthFrontRejectionAbcSbcArgs) -> Result<(), CliError> {
    let GrowthFrontRejectionAbcSbcArgs {
        input,
        diffusion_um2_per_time,
        carrying_capacity,
        final_time,
        time_step,
        front_threshold_fraction,
        mass_scale,
        growth_rate_prior_min,
        growth_rate_prior_max,
        epsilon,
        posterior_draws,
        maximum_proposals_per_replicate,
        replicates,
        coverage_probability,
        maximum_cell_steps_per_simulation,
        seed,
        out,
    } = args;
    let input_path = input;
    let output_path = out;
    let (_, initial) = read_initial(
        &input_path,
        "SBI SBC input must be a regular file within 16 MiB",
    )?;
    let result = growth_front_rejection_abc_sbc(GrowthFrontRejectionAbcSbcSpec {
        initial,
        diffusion_um2_per_time,
        carrying_capacity,
        final_time,
        time_step,
        front_threshold_fraction,
        mass_scale,
        growth_rate_prior_min,
        growth_rate_prior_max,
        epsilon,
        posterior_draws,
        maximum_proposals_per_replicate,
        replicates,
        coverage_probability,
        maximum_cell_steps_per_simulation,
        seed,
    })
    .map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(&output_path, &result)
}
