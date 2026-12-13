use clap::Subcommand;
use marklab_causal::{
    binary_confounder_bias_sensitivity, compute_spatial_exposure_mapping,
    estimate_gaussian_expected_information_gain, manski_bounded_outcome_ate,
    randomized_binary_interference, rosenbaum_sign_sensitivity,
};

use crate::cli_error::{into_marklab_error, CliError};
use crate::spec_files::SpecFiles;

#[derive(Debug, Subcommand)]
pub(crate) enum CausalCommand {
    /// Estimate randomized treatment effects under declared spatial interference.
    RandomizedInterference(SpecFiles),
    /// Compute neighborhood exposure under a declared interference graph.
    ExposureMapping(SpecFiles),
    /// Estimate expected information gain for a Gaussian observation design.
    GaussianEig(SpecFiles),
    /// Evaluate effect sensitivity to a declared unmeasured confounder.
    BiasSensitivity(SpecFiles),
    /// Compute treatment-effect bounds from bounded outcomes.
    ManskiBounds(SpecFiles),
    /// Bound matched-pair sign-test evidence under hidden assignment bias.
    RosenbaumSignSensitivity(SpecFiles),
}

pub(crate) fn run_cli(command: CausalCommand) -> Result<(), CliError> {
    match command {
        CausalCommand::RandomizedInterference(files) => {
            files.run("causal", randomized_binary_interference)
        }
        CausalCommand::ExposureMapping(files) => {
            files.run("causal", compute_spatial_exposure_mapping)
        }
        CausalCommand::GaussianEig(files) => {
            files.run("causal", estimate_gaussian_expected_information_gain)
        }
        CausalCommand::BiasSensitivity(files) => {
            files.run("causal", binary_confounder_bias_sensitivity)
        }
        CausalCommand::ManskiBounds(files) => files.run("causal", manski_bounded_outcome_ate),
        CausalCommand::RosenbaumSignSensitivity(files) => {
            files.run("causal", rosenbaum_sign_sensitivity)
        }
    }
}

pub(crate) fn execute(command: CausalCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
