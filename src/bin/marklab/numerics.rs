use std::{fmt::Display, path::PathBuf};

use clap::Subcommand;
use marklab_numerics::evaluate_stable_primitives;
use serde::Serialize;

use super::exclusive_json_output;
use crate::cli_error::{into_marklab_error, CliError};
use crate::spec_files::{input_help, SpecFiles};

const MAXIMUM_INPUT_BYTES: u64 = 16 * 1024 * 1024;

// Each variant supplies the `input` help with `input_help`.
#[derive(Debug, clap::Args)]
pub(crate) struct RequestFiles {
    #[arg(long)]
    input: PathBuf,
    /// New JSON result file; it must not already exist.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Debug, Subcommand)]
pub(crate) enum NumericsCommand {
    /// Decompose discrete two-source information with the declared Williams-Beer I_min estimator.
    #[command(mut_args(input_help(
        "Strict joint-count table and categorical variable declarations"
    )))]
    PartialInformationDecomposition(RequestFiles),
    /// Measure local axial orientation and resolved nematic defects on a declared grid.
    #[command(mut_args(input_help("Strict oriented-cell, window and field-grid specification")))]
    NematicOrientation(RequestFiles),
    /// Measure distance-dependent enrichment for ordered pairs of cell classes.
    #[command(mut_args(input_help("Strict categorical co-occurrence JSON request")))]
    CategoricalCoOccurrence(RequestFiles),
    /// Compare categorical edge counts with a fixed-count label null.
    #[command(mut_args(input_help("Strict categorical enrichment JSON request")))]
    CategoricalEnrichment(RequestFiles),
    /// Evaluate numerically stable probability and matrix primitives.
    StablePrimitives(SpecFiles),
    /// Measure local spatial association in multivariate observations.
    LocalMultivariateMoran(super::local_multivariate::Arguments),
    /// Measure bond-orientational (k-atic) order of cell positions.
    #[command(mut_args(input_help("Strict marklab.bond_orientational_order_request JSON")))]
    BondOrientationalOrder(RequestFiles),
    /// Compute the structure factor and hyperuniformity indices of cells in a rectangle.
    #[command(mut_args(input_help("Strict marklab.hyperuniformity_request JSON")))]
    Hyperuniformity(RequestFiles),
    /// Predict a cell-level value by ordinary kriging, with leave-one-block-out checks.
    #[command(mut_args(input_help("Strict marklab.ordinary_kriging_request JSON")))]
    OrdinaryKriging(RequestFiles),
    /// Measure box-counting dimension and gliding-box lacunarity of a declared binary mask.
    #[command(mut_args(input_help("Strict marklab.lacunarity_fractal_dimension_request JSON")))]
    LacunarityFractalDimension(RequestFiles),
    /// Estimate mutual information between two cell marks with a spatially blocked null.
    #[command(mut_args(input_help("Strict marklab.mutual_information_request JSON")))]
    MutualInformation(RequestFiles),
    /// Estimate the Landy–Szalay two-point correlation against a declared random catalog.
    #[command(mut_args(input_help("Strict marklab.landy_szalay_request JSON")))]
    LandySzalay(RequestFiles),
    /// Build the Mapper graph of cell features over a one-dimensional lens.
    #[command(mut_args(input_help("Strict marklab.mapper_graph_request JSON")))]
    MapperGraph(RequestFiles),
    /// Measure Morisita quadrat dispersion of cells inside a tissue window.
    #[command(mut_args(input_help("Strict marklab.morisita_dispersion_request JSON")))]
    MorisitaDispersion(RequestFiles),
}

pub(crate) fn run_cli(command: NumericsCommand) -> Result<(), CliError> {
    match command {
        NumericsCommand::PartialInformationDecomposition(files) => files.run(
            "partial information input must be a regular file within 16 MiB",
            marklab::marks::partial_information_decomposition_from_json,
        ),
        NumericsCommand::NematicOrientation(files) => files.run(
            "nematic input must be a regular file within 16 MiB",
            marklab::structure::nematic_orientation_from_json,
        ),
        NumericsCommand::CategoricalCoOccurrence(files) => files.run(
            "categorical co-occurrence input must be a regular file within 16 MiB",
            marklab::marks::categorical_cooccurrence_from_json,
        ),
        NumericsCommand::CategoricalEnrichment(files) => files.run(
            "categorical enrichment input must be a regular file within 16 MiB",
            marklab::marks::categorical_enrichment_from_json,
        ),
        NumericsCommand::StablePrimitives(files) => {
            files.run("numerics", evaluate_stable_primitives)
        }
        NumericsCommand::LocalMultivariateMoran(args) => {
            super::local_multivariate::run_direct(args)
        }
        NumericsCommand::BondOrientationalOrder(files) => files.run(
            "bond-orientational order input must be a regular file within 16 MiB",
            marklab::structure::bond_orientational_order_from_json,
        ),
        NumericsCommand::Hyperuniformity(files) => files.run(
            "hyperuniformity input must be a regular file within 16 MiB",
            marklab::structure::hyperuniformity_from_json,
        ),
        NumericsCommand::OrdinaryKriging(files) => files.run(
            "kriging input must be a regular file within 16 MiB",
            marklab::structure::ordinary_kriging_from_json,
        ),
        NumericsCommand::LacunarityFractalDimension(files) => files.run(
            "lacunarity input must be a regular file within 16 MiB",
            marklab::structure::lacunarity_fractal_dimension_from_json,
        ),
        NumericsCommand::MutualInformation(files) => files.run(
            "mutual-information input must be a regular file within 16 MiB",
            marklab::marks::mutual_information_from_json,
        ),
        NumericsCommand::LandySzalay(files) => files.run(
            "Landy-Szalay input must be a regular file within 16 MiB",
            marklab::structure::landy_szalay_from_json,
        ),
        NumericsCommand::MapperGraph(files) => files.run(
            "Mapper input must be a regular file within 16 MiB",
            marklab::structure::mapper_graph_from_json,
        ),
        NumericsCommand::MorisitaDispersion(files) => files.run(
            "Morisita input must be a regular file within 16 MiB",
            marklab::structure::morisita_dispersion_from_json,
        ),
    }
}

impl RequestFiles {
    fn run<R: Serialize, E: Display>(
        self,
        invalid_input: &str,
        analyze: impl FnOnce(&[u8]) -> Result<R, E>,
    ) -> Result<(), CliError> {
        let bytes =
            super::input_file::read_regular_file(&self.input, MAXIMUM_INPUT_BYTES, invalid_input)?;
        let result = analyze(&bytes).map_err(|error| CliError::Input(error.to_string()))?;
        drop(bytes);
        exclusive_json_output::publish_json(&self.out, &result, "numerics")
    }
}

pub(crate) fn execute(command: NumericsCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
