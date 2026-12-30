use crate::{
    inhomogeneous_spatial::g_workflow::encode_pair_correlation_result,
    spatial::{InhomogeneousPairCorrelationAnalysisNode, InhomogeneousPairCorrelationConfig},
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
    /// Bandwidth of the estimated spatial intensity, in micrometers.
    #[arg(long)]
    pub intensity_bandwidth_um: f64,
    /// Pair-correlation kernel bandwidth in µm.
    #[arg(long)]
    pub pair_bandwidth_um: f64,
    #[command(flatten)]
    pub intensity: IntensityNullArgs,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, window, _) = prepare(PrepareRequest {
        source: &request.source,
        memory_budget_mib: request.intensity.memory_budget_mib,
        store_id: "inhomogeneous-pair-correlation-store",
        analysis: SpatialAnalysis::Inhomogeneous,
        source_change_message:
            "inhomogeneous pair-correlation source changed while its durable input was prepared",
    })?;
    let intensity_config = request.intensity.config(
        request.radii_um,
        request.intensity_bandwidth_um,
        None,
        pattern.len(),
        project.memory_bytes,
    )?;
    let config =
        InhomogeneousPairCorrelationConfig::new(intensity_config, request.pair_bandwidth_um)
            .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "inhomogeneous-pair-correlation",
            schema: ("marklab.inhomogeneous_pair_correlation", 1),
            out: &request.source.out,
        },
        &pattern,
        &window,
        &config,
        InhomogeneousPairCorrelationAnalysisNode::new,
        encode_pair_correlation_result,
    )
}
