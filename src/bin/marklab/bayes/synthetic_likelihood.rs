use marklab_sbi::{synthetic_likelihood_growth_front, SyntheticLikelihoodGrowthFrontSpec};
use marklab_simulation::GrowthFrontInitialPoint;
use serde::Deserialize;

use super::cli_schema::SyntheticLikelihoodGrowthFrontArgs;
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

pub(super) fn run(args: SyntheticLikelihoodGrowthFrontArgs) -> Result<(), CliError> {
    let SyntheticLikelihoodGrowthFrontArgs {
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
    let bytes = super::read_input(
        &input_path,
        "synthetic-likelihood input must be a regular file within 16 MiB",
    )?;
    let input: Input = serde_json::from_slice(&bytes)?;
    let result = synthetic_likelihood_growth_front(SyntheticLikelihoodGrowthFrontSpec {
        initial: input
            .initial
            .into_iter()
            .map(|row| GrowthFrontInitialPoint {
                position_um: row.position_um,
                density: row.density,
            })
            .collect(),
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
