use clap::Subcommand;
use marklab_policy::{
    determine_result_maturity, evaluate_validation_ladder, select_execution_mode,
};

use crate::cli_error::{into_marklab_error, CliError};
use crate::spec_files::SpecFiles;

#[derive(Debug, Subcommand)]
pub(crate) enum PolicyCommand {
    /// Determine the supported claim level from declared validation evidence.
    DetermineMaturity(SpecFiles),
    /// Select an execution mode under declared data and resource constraints.
    SelectMode(SpecFiles),
    /// Evaluate the declared stages of a scientific validation ladder.
    ValidationLadder(SpecFiles),
}

pub(crate) fn run_cli(command: PolicyCommand) -> Result<(), CliError> {
    match command {
        PolicyCommand::DetermineMaturity(files) => files.run("policy", determine_result_maturity),
        PolicyCommand::SelectMode(files) => files.run("policy", select_execution_mode),
        PolicyCommand::ValidationLadder(files) => files.run("policy", evaluate_validation_ladder),
    }
}

pub(crate) fn execute(command: PolicyCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
