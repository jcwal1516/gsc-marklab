use std::{
    fmt::Display,
    path::{Path, PathBuf},
};

use clap::Subcommand;
use marklab_numerics::{evaluate_stable_primitives, StablePrimitivesSpec};
use serde::Serialize;

use super::exclusive_json_output;
use crate::cli_error::{into_marklab_error, CliError};

const MAXIMUM_INPUT_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Subcommand)]
pub(crate) enum NumericsCommand {
    /// Decompose discrete two-source information with the declared Williams-Beer I_min estimator.
    PartialInformationDecomposition {
        /// Strict joint-count table and categorical variable declarations.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure local axial orientation and resolved nematic defects on a declared grid.
    NematicOrientation {
        /// Strict oriented-cell, window and field-grid specification.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure distance-dependent enrichment between ordered cell classes.
    CategoricalCoOccurrence(super::co_occurrence::Arguments),
    /// Compare categorical edge counts with a fixed-count label null.
    CategoricalEnrichment {
        /// Strict categorical enrichment JSON request.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Evaluate numerically stable probability and matrix primitives.
    StablePrimitives {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure local spatial association in multivariate observations.
    LocalMultivariateMoran(super::local_multivariate::Arguments),
    /// Measure bond-orientational (k-atic) order of cell positions.
    BondOrientationalOrder {
        /// Strict marklab.bond_orientational_order_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compute the structure factor and hyperuniformity indices of cells in a rectangle.
    Hyperuniformity {
        /// Strict marklab.hyperuniformity_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Predict a cell-level value by ordinary kriging, with leave-one-block-out checks.
    OrdinaryKriging {
        /// Strict marklab.ordinary_kriging_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure box-counting dimension and gliding-box lacunarity of a declared binary mask.
    LacunarityFractalDimension {
        /// Strict marklab.lacunarity_fractal_dimension_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Estimate mutual information between two cell marks with a spatially blocked null.
    MutualInformation {
        /// Strict marklab.mutual_information_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Estimate the Landy–Szalay two-point correlation against a declared random catalog.
    LandySzalay {
        /// Strict marklab.landy_szalay_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Build the Mapper graph of cell features over a one-dimensional lens.
    MapperGraph {
        /// Strict marklab.mapper_graph_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure Morisita quadrat dispersion of cells inside a tissue window.
    MorisitaDispersion {
        /// Strict marklab.morisita_dispersion_request JSON.
        #[arg(long)]
        input: PathBuf,
        /// New JSON result file; it must not already exist.
        #[arg(long)]
        out: PathBuf,
    },
}

pub(crate) fn run_cli(command: NumericsCommand) -> Result<(), CliError> {
    match command {
        NumericsCommand::PartialInformationDecomposition { input, out } => run_request(
            &input,
            &out,
            "partial information input must be a regular file within 16 MiB",
            marklab::marks::partial_information_decomposition_from_json,
        ),
        NumericsCommand::NematicOrientation { input, out } => run_request(
            &input,
            &out,
            "nematic input must be a regular file within 16 MiB",
            marklab::structure::nematic_orientation_from_json,
        ),
        NumericsCommand::CategoricalCoOccurrence(args) => super::co_occurrence::run(args),
        NumericsCommand::CategoricalEnrichment { input, out } => run_request(
            &input,
            &out,
            "categorical enrichment input must be a regular file within 16 MiB",
            marklab::marks::categorical_enrichment_from_json,
        ),
        NumericsCommand::StablePrimitives { input, out } => run(input, out),
        NumericsCommand::LocalMultivariateMoran(args) => {
            super::local_multivariate::run_direct(args)
        }
        NumericsCommand::BondOrientationalOrder { input, out } => run_request(
            &input,
            &out,
            "bond-orientational order input must be a regular file within 16 MiB",
            marklab::structure::bond_orientational_order_from_json,
        ),
        NumericsCommand::Hyperuniformity { input, out } => run_request(
            &input,
            &out,
            "hyperuniformity input must be a regular file within 16 MiB",
            marklab::structure::hyperuniformity_from_json,
        ),
        NumericsCommand::OrdinaryKriging { input, out } => run_request(
            &input,
            &out,
            "kriging input must be a regular file within 16 MiB",
            marklab::structure::ordinary_kriging_from_json,
        ),
        NumericsCommand::LacunarityFractalDimension { input, out } => run_request(
            &input,
            &out,
            "lacunarity input must be a regular file within 16 MiB",
            marklab::structure::lacunarity_fractal_dimension_from_json,
        ),
        NumericsCommand::MutualInformation { input, out } => run_request(
            &input,
            &out,
            "mutual-information input must be a regular file within 16 MiB",
            marklab::marks::mutual_information_from_json,
        ),
        NumericsCommand::LandySzalay { input, out } => run_request(
            &input,
            &out,
            "Landy-Szalay input must be a regular file within 16 MiB",
            marklab::structure::landy_szalay_from_json,
        ),
        NumericsCommand::MapperGraph { input, out } => run_request(
            &input,
            &out,
            "Mapper input must be a regular file within 16 MiB",
            marklab::structure::mapper_graph_from_json,
        ),
        NumericsCommand::MorisitaDispersion { input, out } => run_request(
            &input,
            &out,
            "Morisita input must be a regular file within 16 MiB",
            marklab::structure::morisita_dispersion_from_json,
        ),
    }
}

/// Read the JSON request at `input`, analyze its bytes and publish the result to `out`.
fn run_request<R: Serialize, E: Display>(
    input: &Path,
    out: &Path,
    invalid_input: &str,
    analyze: impl FnOnce(&[u8]) -> Result<R, E>,
) -> Result<(), CliError> {
    let bytes = super::input_file::read_regular_file(input, MAXIMUM_INPUT_BYTES, invalid_input)?;
    let result = analyze(&bytes).map_err(|error| CliError::Input(error.to_string()))?;
    drop(bytes);
    publish_json(out, &result)
}

fn run(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = super::input_file::read_specification(&input)?;
    let spec: StablePrimitivesSpec = serde_json::from_slice(&bytes)?;
    let result =
        evaluate_stable_primitives(spec).map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(&out, &result)
}

fn publish_json(path: &Path, result: &impl Serialize) -> Result<(), CliError> {
    exclusive_json_output::publish_json(path, result, "numerics")
}

pub(crate) fn execute(command: NumericsCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
