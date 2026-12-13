use std::path::PathBuf;

use crate::{
    categorical_pair_workflow,
    marks::{CategoricalPairAnalysisNode, CategoricalPairConfig, CategoricalPairLimits},
    MarklabError, Result,
};

use super::{
    categorical_mark_project::{prepare, CategoricalAnalysis, PrepareRequest},
    spatial_project::SpatialCommand,
};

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
    /// Compartment level of the source cells.
    #[arg(long)]
    pub source_level: String,
    /// Compartment level of the target cells.
    #[arg(long)]
    pub target_level: String,
    /// Comma-separated radii in µm.
    #[arg(long, value_delimiter = ',')]
    pub radii_um: Vec<f64>,
    /// Number of label permutations.
    #[arg(long)]
    pub permutations: usize,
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
    /// Maximum number of pair evaluations across null replicates.
    #[arg(
        long = "max-null-pair-evaluations",
        value_name = "MAX_NULL_PAIR_EVALUATIONS"
    )]
    pub maximum_null_pair_evaluations: usize,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, marks) = prepare(PrepareRequest {
        project: &request.project,
        cells: &request.cells,
        mask: &request.mask,
        memory_budget_mib: request.memory_budget_mib,
        store_id: "categorical-pair-store",
        analysis: CategoricalAnalysis::Pair,
    })?;
    let input = marks.input(&project.catalog)?;
    let limits = CategoricalPairLimits {
        maximum_points: marks.pattern.len(),
        maximum_radii: request.radii_um.len(),
        maximum_directed_pairs: request.maximum_pair_visits,
        maximum_permutation_pair_evaluations: request.maximum_null_pair_evaluations,
        maximum_retained_bytes: project.memory_bytes,
    }
    .checked()
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = CategoricalPairConfig::new(
        request.radii_um,
        request.source_level,
        request.target_level,
        request.permutations,
        request.seed,
        request.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "categorical-pair",
            schema: ("marklab.categorical_pair", 2),
            out: &request.out,
        },
        &input,
        &marks.window,
        &config,
        CategoricalPairAnalysisNode::new,
        |output, _, _, _| categorical_pair_workflow::encode_result(output),
    )
}
