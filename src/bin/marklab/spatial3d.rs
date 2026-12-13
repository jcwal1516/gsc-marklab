use clap::Subcommand;
use marklab_spatial3d::{
    build_spatial_graph3d, directed_cross_k3d, homogeneous_k3d, inhomogeneous_k3d, voxel_window_k3d,
};

use crate::cli_error::{into_marklab_error, CliError};
use crate::spatial3d_registered;
use crate::spec_files::SpecFiles;

#[derive(Debug, Subcommand)]
pub(crate) enum Spatial3dCommand {
    /// Estimate a three-dimensional K function in a declared window.
    KFunction(SpecFiles),
    /// Estimate a three-dimensional K function within a voxel window.
    VoxelKFunction(SpecFiles),
    /// Propagate serial-section registration into a voxel-window K analysis.
    RegisteredSerialVoxelK(SpecFiles),
    /// Compare longitudinal voxel-window K curves under registration uncertainty.
    RegisteredLongitudinalVoxelKChange(SpecFiles),
    /// Estimate an intensity-reweighted three-dimensional K function.
    InhomogeneousK(SpecFiles),
    /// Estimate a directed cross-type three-dimensional K function.
    CrossK(SpecFiles),
    /// Build a three-dimensional spatial neighbor graph.
    SpatialGraph(SpecFiles),
}

pub(crate) fn run_cli(command: Spatial3dCommand) -> Result<(), CliError> {
    match command {
        Spatial3dCommand::KFunction(files) => files.run("spatial3d", homogeneous_k3d),
        Spatial3dCommand::VoxelKFunction(files) => files.run("spatial3d", voxel_window_k3d),
        Spatial3dCommand::RegisteredSerialVoxelK(files) => files.run_bytes("spatial3d", |bytes| {
            spatial3d_registered::prepare(bytes)
                .and_then(|prepared| spatial3d_registered::execute(&prepared))
                .map_err(|error| CliError::Input(error.to_string()))
        }),
        Spatial3dCommand::RegisteredLongitudinalVoxelKChange(files) => {
            files.run_bytes("spatial3d", |bytes| {
                spatial3d_registered::longitudinal::prepare(bytes)
                    .and_then(|prepared| spatial3d_registered::longitudinal::execute(&prepared))
                    .map_err(|error| CliError::Input(error.to_string()))
            })
        }
        Spatial3dCommand::InhomogeneousK(files) => files.run("spatial3d", inhomogeneous_k3d),
        Spatial3dCommand::CrossK(files) => files.run("spatial3d", directed_cross_k3d),
        Spatial3dCommand::SpatialGraph(files) => files.run("spatial3d", build_spatial_graph3d),
    }
}

pub(crate) fn execute(command: Spatial3dCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
