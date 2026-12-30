use crate::{
    spatial::{SpatialResultDocument, TranslationSpatialAnalysisNode, TranslationSpatialConfig},
    MarklabError, Result,
};

use super::{
    spatial_args::{ProjectSourceArgs, TranslationCsrArgs},
    spatial_project::{prepare, PrepareRequest, SpatialAnalysis, SpatialCommand},
};

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub source: ProjectSourceArgs,
    /// Comma-separated radii in µm.
    #[arg(long, value_delimiter = ',')]
    pub radii_um: Vec<f64>,
    #[command(flatten)]
    pub csr: TranslationCsrArgs,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, window, sources) = prepare(PrepareRequest {
        source: &request.source,
        memory_budget_mib: request.csr.simulation.memory_budget_mib,
        store_id: "translation-spatial-store",
        analysis: SpatialAnalysis::Translation,
        source_change_message:
            "translation spatial source changed while its durable input was prepared",
    })?;
    let limits = request
        .csr
        .limits(pattern.len(), request.radii_um.len(), project.memory_bytes)?;
    let simulation = &request.csr.simulation;
    let config = TranslationSpatialConfig::new(
        request.radii_um,
        simulation.simulations,
        simulation.seed,
        simulation.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run_with_sources(
        SpatialCommand {
            name: "translation-spatial",
            schema: ("marklab.translation_spatial", 1),
            out: &request.source.out,
        },
        (&pattern, &window),
        sources,
        &config,
        TranslationSpatialAnalysisNode::new_with_sources,
        |output| SpatialResultDocument::new(output)?.to_json_pretty(),
    )
}
