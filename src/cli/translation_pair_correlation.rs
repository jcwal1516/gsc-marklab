use std::path::PathBuf;

use crate::{
    spatial::{
        TranslationPairCorrelationAnalysisNode, TranslationPairCorrelationConfig,
        TranslationPairCorrelationResultDocument, TranslationSpatialLimits,
    },
    MarklabError, Result,
};

use super::spatial_project::{prepare, PrepareRequest, SpatialAnalysis, SpatialCommand};

#[derive(clap::Args, Debug)]
pub struct Request {
    /// Durable project directory that caches results.
    #[arg(long)]
    pub project: PathBuf,
    /// Cell table (CSV or Parquet).
    #[arg(long)]
    pub cells: PathBuf,
    /// Tissue mask (GeoJSON).
    #[arg(long)]
    pub mask: PathBuf,
    /// New JSON file for the result; it must not already exist.
    #[arg(long)]
    pub out: PathBuf,
    /// Comma-separated radii in µm.
    #[arg(long, value_delimiter = ',')]
    pub radii_um: Vec<f64>,
    /// Kernel bandwidth in µm.
    #[arg(long)]
    pub bandwidth_um: f64,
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
    /// Maximum number of cell pairs visited.
    #[arg(long = "max-pair-visits", value_name = "MAX_PAIR_VISITS")]
    pub maximum_pair_visits: usize,
    /// Upper bound on overlap evaluations.
    #[arg(
        long = "max-overlap-evaluations",
        value_name = "MAX_OVERLAP_EVALUATIONS"
    )]
    pub maximum_overlap_evaluations: usize,
    /// Upper bound on overlap candidate work.
    #[arg(
        long = "max-overlap-candidate-work",
        value_name = "MAX_OVERLAP_CANDIDATE_WORK"
    )]
    pub maximum_overlap_candidate_work: usize,
    /// Upper bound on overlap output vertices.
    #[arg(
        long = "max-overlap-output-vertices",
        value_name = "MAX_OVERLAP_OUTPUT_VERTICES"
    )]
    pub maximum_overlap_output_vertices: usize,
    /// Maximum number of random points drawn for CSR simulations.
    #[arg(long = "max-csr-draws", value_name = "MAX_CSR_DRAWS")]
    pub maximum_csr_draws: usize,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, window) = prepare(PrepareRequest {
        project: &request.project,
        cells: &request.cells,
        mask: &request.mask,
        memory_budget_mib: request.memory_budget_mib,
        store_id: "translation-pair-correlation-store",
        analysis: SpatialAnalysis::Translation,
        source_change_message:
            "translation pair-correlation source changed while its durable input was prepared",
    })?;
    let limits = TranslationSpatialLimits {
        maximum_points: pattern.len().max(1),
        maximum_radii: request.radii_um.len().max(1),
        maximum_pair_visits: request.maximum_pair_visits,
        maximum_overlap_evaluations: request.maximum_overlap_evaluations,
        maximum_overlap_candidate_work: request.maximum_overlap_candidate_work,
        maximum_overlap_output_vertices: request.maximum_overlap_output_vertices,
        maximum_csr_draws: request.maximum_csr_draws,
        maximum_retained_bytes: project.memory_bytes,
    }
    .checked()
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = TranslationPairCorrelationConfig::new(
        request.radii_um,
        request.bandwidth_um,
        request.simulations,
        request.seed,
        request.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run_with_sources(
        SpatialCommand {
            name: "translation-pair-correlation",
            schema: ("marklab.translation_pair_correlation", 1),
            out: &request.out,
        },
        (&pattern, &window),
        (&request.cells, &request.mask),
        &config,
        TranslationPairCorrelationAnalysisNode::new_with_sources,
        |output| TranslationPairCorrelationResultDocument::new(output)?.to_json_pretty(),
    )
}
