use clap::Subcommand;
use serde::{Deserialize, Serialize};

use self::{
    atlas::run_atlas, landmark_uncertainty::run_landmark_uncertainty,
    lddmm_landmarks::run_lddmm_landmarks, nonrigid::run_nonrigid,
    probabilistic_svf::run_probabilistic_svf, svf::run_svf,
};
use crate::cli_error::{into_marklab_error, CliError};
use crate::spec_files::SpecFiles;

mod atlas;
mod landmark_uncertainty;
mod lddmm_landmarks;
mod nonrigid;
mod probabilistic_svf;
mod svf;

#[derive(Debug, Subcommand)]
pub(crate) enum RegistrationCommand {
    /// Register images with a nonrigid displacement model.
    Nonrigid(SpecFiles),
    /// Register images through a stationary velocity field.
    Svf(SpecFiles),
    /// Register landmarks through a diffeomorphic deformation model.
    LddmmLandmarks(SpecFiles),
    /// Estimate uncertainty in stationary-velocity-field registration.
    ProbabilisticSvf(SpecFiles),
    /// Propagate declared landmark uncertainty through registration.
    LandmarkUncertainty(SpecFiles),
    /// Build a multi-specimen atlas by biological similarity without physical registration.
    Atlas(SpecFiles),
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RegistrationImage {
    frame: String,
    spacing_um: [f64; 2],
    pixels: Vec<Vec<f64>>,
}

impl RegistrationImage {
    fn size(&self) -> (usize, usize) {
        (self.pixels.len(), self.pixels.first().map_or(0, Vec::len))
    }

    fn is_finite_grid(&self, (height, width): (usize, usize)) -> bool {
        self.spacing_um
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
            && self.pixels.len() == height
            && self
                .pixels
                .iter()
                .all(|row| row.len() == width && row.iter().all(|value| value.is_finite()))
    }
}

pub(crate) fn run_cli(command: RegistrationCommand) -> Result<(), CliError> {
    match command {
        RegistrationCommand::Nonrigid(SpecFiles { input, out }) => run_nonrigid(input, out),
        RegistrationCommand::Svf(SpecFiles { input, out }) => run_svf(input, out),
        RegistrationCommand::LddmmLandmarks(SpecFiles { input, out }) => {
            run_lddmm_landmarks(input, out)
        }
        RegistrationCommand::ProbabilisticSvf(SpecFiles { input, out }) => {
            run_probabilistic_svf(input, out)
        }
        RegistrationCommand::LandmarkUncertainty(SpecFiles { input, out }) => {
            run_landmark_uncertainty(input, out)
        }
        RegistrationCommand::Atlas(SpecFiles { input, out }) => run_atlas(input, out),
    }
}

pub(crate) fn execute(command: RegistrationCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
