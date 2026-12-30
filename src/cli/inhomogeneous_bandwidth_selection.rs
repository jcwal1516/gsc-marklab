use crate::{
    inhomogeneous_spatial::bandwidth_workflow::encode_selected_spatial_result,
    spatial::{
        GaussianBandwidthSelectedSpatialAnalysisNode, GaussianBandwidthSelectionConfig,
        GaussianBandwidthSelectionLimits,
    },
    MarklabError, Result,
};

use super::{
    spatial_args::{IntensityNullArgs, ProjectSourceArgs},
    spatial_project::{prepare, PrepareRequest, SpatialAnalysis, SpatialCommand},
};

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub source: ProjectSourceArgs,
    /// Comma-separated radii in µm.
    #[arg(long, value_delimiter = ',')]
    pub radii_um: Vec<f64>,
    /// Prespecified candidate intensity bandwidths, in micrometers.
    #[arg(long, value_delimiter = ',')]
    pub candidate_bandwidths_um: Vec<f64>,
    #[command(flatten)]
    pub intensity: IntensityNullArgs,
    /// Upper bound on bandwidth candidates.
    #[arg(
        long = "max-bandwidth-candidates",
        value_name = "MAX_BANDWIDTH_CANDIDATES"
    )]
    pub maximum_bandwidth_candidates: usize,
    /// Upper bound on selection intensity evaluations.
    #[arg(
        long = "max-selection-intensity-evaluations",
        value_name = "MAX_SELECTION_INTENSITY_EVALUATIONS"
    )]
    pub maximum_selection_intensity_evaluations: usize,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, window, _) = prepare(PrepareRequest {
        source: &request.source,
        memory_budget_mib: request.intensity.memory_budget_mib,
        store_id: "gaussian-bandwidth-selected-spatial-store",
        analysis: SpatialAnalysis::Inhomogeneous,
        source_change_message:
            "Gaussian bandwidth-selection source changed while its durable input was prepared",
    })?;
    let intensity = &request.intensity;
    let analysis_limits =
        intensity.limits(pattern.len(), request.radii_um.len(), project.memory_bytes)?;
    let selection_limits = GaussianBandwidthSelectionLimits::new(
        request.maximum_bandwidth_candidates,
        request.maximum_selection_intensity_evaluations,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = GaussianBandwidthSelectionConfig::new(
        request.radii_um,
        request.candidate_bandwidths_um,
        [intensity.grid_x, intensity.grid_y],
        intensity.simulations,
        intensity.seed,
        intensity.alpha,
        intensity.minimum_intensity_per_um2,
        analysis_limits,
        selection_limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "gaussian-bandwidth-selected-spatial",
            schema: ("marklab.gaussian_bandwidth_selected_spatial", 1),
            out: &request.source.out,
        },
        &pattern,
        &window,
        &config,
        GaussianBandwidthSelectedSpatialAnalysisNode::new,
        encode_selected_spatial_result,
    )
}
