use std::path::PathBuf;

use crate::{
    compartments::{BinaryCompartmentPartition2D, CompartmentPartitionLimits},
    geom::window::single_frame_registry,
    inhomogeneous_spatial::compartment_workflow::encode_piecewise_compartment_result,
    spatial::{
        InhomogeneousSpatialError, PiecewiseCompartmentSpatialAnalysisNode,
        PiecewiseCompartmentSpatialConfig, PiecewiseCompartmentSpatialLimits,
    },
    CoordinateFrameId, MarklabError, ObservationWindow2D, ObservationWindowLimits, Pattern, Result,
    TumorMask,
};

use super::{
    project_runtime::{read_bounded_utf8, source_artifact},
    spatial_args::SimulationArgs,
    spatial_project::{
        load_cells_within_budget, memory_budget_bytes, SpatialCommand, SpatialProject,
    },
};

const SOURCE_CELLS_KIND: &str = "application/vnd.marklab.source.point-table;version=1";
const SOURCE_OBSERVATION_KIND: &str = "application/vnd.marklab.source.observation-window;version=1";
const SOURCE_NEGATIVE_KIND: &str =
    "application/vnd.marklab.source.negative-compartment-window;version=1";
const SOURCE_POSITIVE_KIND: &str =
    "application/vnd.marklab.source.positive-compartment-window;version=1";
const FRAME_ID: &str = "piecewise-compartment-spatial-physical-xy-um";

#[derive(clap::Args, Debug)]
pub struct PiecewiseSourceArgs {
    /// Durable project directory that caches results.
    #[arg(long)]
    pub project: PathBuf,
    /// Cell table (CSV or Parquet).
    #[arg(long)]
    pub cells: PathBuf,
    /// Mask defining the observed tissue region.
    #[arg(long)]
    pub observation_mask: PathBuf,
    /// Mask defining the negative spatial compartment.
    #[arg(long)]
    pub negative_mask: PathBuf,
    /// Mask defining the positive spatial compartment.
    #[arg(long)]
    pub positive_mask: PathBuf,
    /// Identifier of the compartment treated as the negative level.
    #[arg(long)]
    pub negative_compartment_id: String,
    /// Identifier of the compartment treated as the positive level.
    #[arg(long)]
    pub positive_compartment_id: String,
    /// New JSON file for the result; it must not already exist.
    #[arg(long)]
    pub out: PathBuf,
    /// Comma-separated radii in µm.
    #[arg(long, value_delimiter = ',')]
    pub radii_um: Vec<f64>,
}

#[derive(clap::Args, Debug)]
pub struct PiecewiseNullArgs {
    #[command(flatten)]
    pub simulation: SimulationArgs,
    /// Upper bound on boundary segments.
    #[arg(long = "max-boundary-segments", value_name = "MAX_BOUNDARY_SEGMENTS")]
    pub maximum_boundary_segments: usize,
    /// Upper bound on compartment queries.
    #[arg(
        long = "max-compartment-queries",
        value_name = "MAX_COMPARTMENT_QUERIES"
    )]
    pub maximum_compartment_queries: usize,
    /// Maximum number of cell pairs visited.
    #[arg(long = "max-pair-visits", value_name = "MAX_PAIR_VISITS")]
    pub maximum_pair_visits: usize,
    /// Upper bound on null draws.
    #[arg(long = "max-null-draws", value_name = "MAX_NULL_DRAWS")]
    pub maximum_null_draws: usize,
}

impl PiecewiseNullArgs {
    pub(super) fn config(
        &self,
        radii_um: Vec<f64>,
        maximum_points: usize,
        maximum_retained_bytes: usize,
    ) -> Result<PiecewiseCompartmentSpatialConfig> {
        let limits = PiecewiseCompartmentSpatialLimits {
            maximum_points,
            maximum_radii: radii_um.len(),
            maximum_compartment_queries: self.maximum_compartment_queries,
            maximum_pair_visits: self.maximum_pair_visits,
            maximum_null_draws: self.maximum_null_draws,
            maximum_retained_bytes,
        }
        .checked()
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
        PiecewiseCompartmentSpatialConfig::new(
            radii_um,
            self.simulation.simulations,
            self.simulation.seed,
            self.simulation.alpha,
            limits,
        )
        .map_err(|error| MarklabError::Validation(error.to_string()))
    }
}

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub source: PiecewiseSourceArgs,
    #[command(flatten)]
    pub null: PiecewiseNullArgs,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, partition) = prepare(
        &request.source,
        &request.null,
        "piecewise-compartment-spatial-store",
    )?;
    let config =
        request
            .null
            .config(request.source.radii_um, pattern.len(), project.memory_bytes)?;
    project.run(
        SpatialCommand {
            name: "piecewise-compartment-spatial",
            schema: ("marklab.piecewise_compartment_spatial", 1),
            out: &request.source.out,
        },
        &pattern,
        &partition,
        &config,
        PiecewiseCompartmentSpatialAnalysisNode::new,
        encode_piecewise_compartment_result,
    )
}

pub(super) fn prepare(
    source: &PiecewiseSourceArgs,
    null: &PiecewiseNullArgs,
    store_id: &str,
) -> Result<(SpatialProject, Pattern, BinaryCompartmentPartition2D)> {
    let sources_before = source_identities(source)?;
    let memory_bytes = memory_budget_bytes(null.simulation.memory_budget_mib)?;
    let window_limits = ObservationWindowLimits::default();
    let observation_text =
        read_bounded_utf8(&source.observation_mask, window_limits.maximum_input_bytes)?;
    let negative_text =
        read_bounded_utf8(&source.negative_mask, window_limits.maximum_input_bytes)?;
    let positive_text =
        read_bounded_utf8(&source.positive_mask, window_limits.maximum_input_bytes)?;
    let mask = TumorMask::from_geojson_str(&observation_text)?;
    // Both piecewise analyses report their retained-byte excess as an inhomogeneous error.
    let pattern =
        load_cells_within_budget(&mask, &source.cells, memory_bytes, |required, maximum| {
            InhomogeneousSpatialError::RetainedByteLimitExceeded { required, maximum }.to_string()
        })?;
    let frame_id = CoordinateFrameId::new(FRAME_ID)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let registry = single_frame_registry(&frame_id)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let parse_window = |text: &str| {
        ObservationWindow2D::framed_from_geojson_str(
            text,
            window_limits,
            &registry,
            frame_id.clone(),
        )
        .map_err(|error| MarklabError::Geometry(error.to_string()))
    };
    let partition = BinaryCompartmentPartition2D::new(
        parse_window(&observation_text)?,
        &source.negative_compartment_id,
        parse_window(&negative_text)?,
        &source.positive_compartment_id,
        parse_window(&positive_text)?,
        CompartmentPartitionLimits::new(null.maximum_boundary_segments)
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    if sources_before != source_identities(source)? {
        return Err(MarklabError::Validation(
            "piecewise compartment source changed while its durable input was prepared".into(),
        ));
    }
    let project = SpatialProject::open(&source.project, store_id, memory_bytes)?;
    Ok((project, pattern, partition))
}

fn source_identities(source: &PiecewiseSourceArgs) -> Result<[crate::workflow::ArtifactRef; 4]> {
    Ok([
        source_artifact(&source.cells, SOURCE_CELLS_KIND)?,
        source_artifact(&source.observation_mask, SOURCE_OBSERVATION_KIND)?,
        source_artifact(&source.negative_mask, SOURCE_NEGATIVE_KIND)?,
        source_artifact(&source.positive_mask, SOURCE_POSITIVE_KIND)?,
    ])
}
