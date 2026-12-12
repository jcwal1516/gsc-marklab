use std::path::{Path, PathBuf};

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
pub struct Request {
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
    /// Number of simulated null patterns.
    #[arg(long)]
    pub simulations: usize,
    /// Random seed; the same seed gives the same result.
    #[arg(long)]
    pub seed: u64,
    /// Significance level.
    #[arg(long)]
    pub alpha: f64,
    /// Memory budget in MiB.
    #[arg(long)]
    pub memory_budget_mib: usize,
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

pub(super) struct PrepareRequest<'a> {
    pub project: &'a Path,
    pub cells: &'a Path,
    pub observation_mask: &'a Path,
    pub negative_mask: &'a Path,
    pub positive_mask: &'a Path,
    pub negative_compartment_id: &'a str,
    pub positive_compartment_id: &'a str,
    pub memory_budget_mib: usize,
    pub maximum_boundary_segments: usize,
    pub store_id: &'static str,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, partition) = prepare(PrepareRequest {
        project: &request.project,
        cells: &request.cells,
        observation_mask: &request.observation_mask,
        negative_mask: &request.negative_mask,
        positive_mask: &request.positive_mask,
        negative_compartment_id: &request.negative_compartment_id,
        positive_compartment_id: &request.positive_compartment_id,
        memory_budget_mib: request.memory_budget_mib,
        maximum_boundary_segments: request.maximum_boundary_segments,
        store_id: "piecewise-compartment-spatial-store",
    })?;
    let limits = PiecewiseCompartmentSpatialLimits {
        maximum_points: pattern.len(),
        maximum_radii: request.radii_um.len(),
        maximum_compartment_queries: request.maximum_compartment_queries,
        maximum_pair_visits: request.maximum_pair_visits,
        maximum_null_draws: request.maximum_null_draws,
        maximum_retained_bytes: project.memory_bytes,
    }
    .checked()
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = PiecewiseCompartmentSpatialConfig::new(
        request.radii_um,
        request.simulations,
        request.seed,
        request.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "piecewise-compartment-spatial",
            schema: ("marklab.piecewise_compartment_spatial", 1),
            out: &request.out,
        },
        &pattern,
        &partition,
        &config,
        PiecewiseCompartmentSpatialAnalysisNode::new,
        encode_piecewise_compartment_result,
    )
}

pub(super) fn prepare(
    request: PrepareRequest<'_>,
) -> Result<(SpatialProject, Pattern, BinaryCompartmentPartition2D)> {
    let sources_before = source_identities(&request)?;
    let memory_bytes = memory_budget_bytes(request.memory_budget_mib)?;
    let window_limits = ObservationWindowLimits::default();
    let observation_text =
        read_bounded_utf8(request.observation_mask, window_limits.maximum_input_bytes)?;
    let negative_text =
        read_bounded_utf8(request.negative_mask, window_limits.maximum_input_bytes)?;
    let positive_text =
        read_bounded_utf8(request.positive_mask, window_limits.maximum_input_bytes)?;
    let mask = TumorMask::from_geojson_str(&observation_text)
        .map_err(|error| MarklabError::Geometry(error.to_string()))?;
    // Both piecewise analyses report their retained-byte excess as an inhomogeneous error.
    let pattern =
        load_cells_within_budget(&mask, request.cells, memory_bytes, |required, maximum| {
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
        request.negative_compartment_id,
        parse_window(&negative_text)?,
        request.positive_compartment_id,
        parse_window(&positive_text)?,
        CompartmentPartitionLimits::new(request.maximum_boundary_segments)
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    if sources_before != source_identities(&request)? {
        return Err(MarklabError::Validation(
            "piecewise compartment source changed while its durable input was prepared".into(),
        ));
    }
    let project = SpatialProject::open(request.project, request.store_id, memory_bytes)?;
    Ok((project, pattern, partition))
}

fn source_identities(request: &PrepareRequest<'_>) -> Result<[crate::workflow::ArtifactRef; 4]> {
    Ok([
        source_artifact(request.cells, SOURCE_CELLS_KIND)?,
        source_artifact(request.observation_mask, SOURCE_OBSERVATION_KIND)?,
        source_artifact(request.negative_mask, SOURCE_NEGATIVE_KIND)?,
        source_artifact(request.positive_mask, SOURCE_POSITIVE_KIND)?,
    ])
}
