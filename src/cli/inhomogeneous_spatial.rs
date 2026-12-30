use crate::{
    inhomogeneous_spatial::workflow::encode_result, spatial::InhomogeneousSpatialAnalysisNode,
    Result,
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
    /// Kernel bandwidth in µm.
    #[arg(long)]
    pub bandwidth_um: f64,
    /// Number of folds for cross-fitted intensity estimation.
    #[arg(long)]
    pub cross_fit_folds: Option<usize>,
    #[command(flatten)]
    pub intensity: IntensityNullArgs,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, window, _) = prepare(PrepareRequest {
        source: &request.source,
        memory_budget_mib: request.intensity.memory_budget_mib,
        store_id: "inhomogeneous-spatial-store",
        analysis: SpatialAnalysis::Inhomogeneous,
        source_change_message:
            "inhomogeneous spatial source changed while its durable input was prepared",
    })?;
    let config = request.intensity.config(
        request.radii_um,
        request.bandwidth_um,
        request.cross_fit_folds,
        pattern.len(),
        project.memory_bytes,
    )?;
    project.run(
        SpatialCommand {
            name: "inhomogeneous-spatial",
            schema: ("marklab.inhomogeneous_spatial", 1),
            out: &request.source.out,
        },
        &pattern,
        &window,
        &config,
        InhomogeneousSpatialAnalysisNode::new,
        encode_result,
    )
}
