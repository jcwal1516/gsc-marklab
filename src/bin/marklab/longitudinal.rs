use clap::Subcommand;
use marklab_longitudinal::{
    kalman_filter_and_smooth, nonlinear_gaussian_filter, particle_filter_and_smooth,
    phylogenetic_spatial_association,
};

use crate::cli_error::{into_marklab_error, CliError};
use crate::spec_files::SpecFiles;

#[derive(Debug, Subcommand)]
pub(crate) enum LongitudinalCommand {
    /// Smooth repeated observations with a linear Gaussian state-space model.
    KalmanSmooth(SpecFiles),
    /// Filter repeated observations with a nonlinear state-space model.
    NonlinearFilter(SpecFiles),
    /// Smooth latent trajectories using particle-based inference.
    ParticleSmooth(SpecFiles),
    /// Assess association between phylogenetic and spatial distances.
    PhylogeneticSpatialAssociation(SpecFiles),
}

pub(crate) fn run_cli(command: LongitudinalCommand) -> Result<(), CliError> {
    match command {
        LongitudinalCommand::KalmanSmooth(files) => {
            files.run("longitudinal", kalman_filter_and_smooth)
        }
        LongitudinalCommand::NonlinearFilter(files) => {
            files.run("longitudinal", nonlinear_gaussian_filter)
        }
        LongitudinalCommand::ParticleSmooth(files) => {
            files.run("longitudinal", particle_filter_and_smooth)
        }
        LongitudinalCommand::PhylogeneticSpatialAssociation(files) => {
            files.run("longitudinal", phylogenetic_spatial_association)
        }
    }
}

pub(crate) fn execute(command: LongitudinalCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
