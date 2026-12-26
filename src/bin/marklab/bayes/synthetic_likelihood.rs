use marklab_sbi::{synthetic_likelihood_growth_front, SyntheticLikelihoodGrowthFrontSpec};

use super::cli_schema::GrowthFrontLikelihoodArgs;
use super::{growth_front_input::read_initial, publish_json, CliError};

pub(super) fn run(args: GrowthFrontLikelihoodArgs) -> Result<(), CliError> {
    let GrowthFrontLikelihoodArgs {
        input,
        diffusion_um2_per_time,
        carrying_capacity,
        final_time,
        time_step,
        front_threshold_fraction,
        observed_final_mass,
        observed_maximum_density,
        mass_noise_sd,
        maximum_density_noise_sd,
        growth_rate_prior_min,
        growth_rate_prior_max,
        replicates,
        covariance_shrinkage,
        iterations,
        burn_in,
        proposal_sd,
        maximum_cell_steps_per_simulation,
        seed,
        out,
    } = args;
    let input_path = input;
    let output_path = out;
    let (_, initial) = read_initial(
        &input_path,
        "synthetic-likelihood input must be a regular file within 16 MiB",
    )?;
    let result = synthetic_likelihood_growth_front(SyntheticLikelihoodGrowthFrontSpec {
        initial,
        diffusion_um2_per_time,
        carrying_capacity,
        final_time,
        time_step,
        front_threshold_fraction,
        observed_final_mass,
        observed_maximum_density,
        mass_noise_sd,
        maximum_density_noise_sd,
        growth_rate_prior_min,
        growth_rate_prior_max,
        replicates,
        covariance_shrinkage,
        iterations,
        burn_in,
        proposal_sd,
        maximum_cell_steps_per_simulation,
        seed,
    })
    .map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(&output_path, &result)
}
