use std::path::PathBuf;

use crate::{
    autocorrelation::{
        ScalarVariogramAnalysisNode, ScalarVariogramBin, ScalarVariogramInferenceDesign,
        ScalarVariogramInferenceLimits,
    },
    marks::ScalarMarkId,
    workflow::WorkflowNode,
    MarklabError, Result,
};

use super::{
    categorical_mark_project::{prepare_nucleus_area, CategoricalAnalysis, PrepareRequest},
    project_runtime::native_runtime_provenance,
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
    /// Distance-bin edges in micrometers.
    #[arg(long, value_delimiter = ',')]
    pub lag_edges_um: Vec<f64>,
    /// Restrict comparisons to the declared histologic compartments.
    #[arg(long)]
    pub condition_by_histologic_compartment: bool,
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
    /// Upper bound on permutation pair evaluations.
    #[arg(
        long = "max-permutation-pair-evaluations",
        value_name = "MAX_PERMUTATION_PAIR_EVALUATIONS"
    )]
    pub maximum_permutation_pair_evaluations: usize,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let bins = bins(&request.lag_edges_um)?;
    let (mut project, marks) = prepare_nucleus_area(PrepareRequest {
        project: &request.project,
        cells: &request.cells,
        mask: &request.mask,
        memory_budget_mib: request.memory_budget_mib,
        store_id: "scalar-variogram-store",
        analysis: CategoricalAnalysis::ScalarVariogram,
    })?;
    let input = marks.input(&project.catalog)?;
    let design = if request.condition_by_histologic_compartment {
        ScalarVariogramInferenceDesign::histologic_compartment_random_labeling(
            request.permutations,
            request.seed,
            request.alpha,
        )
    } else {
        ScalarVariogramInferenceDesign::random_labeling(
            request.permutations,
            request.seed,
            request.alpha,
        )
    }
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let limits = ScalarVariogramInferenceLimits::new(
        marks.pattern.len(),
        request.maximum_pair_visits,
        request.maximum_permutation_pair_evaluations,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let mark_id = ScalarMarkId::new("nucleus_area_um2")
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let command = SpatialCommand {
        name: "scalar-variogram",
        schema: ("marklab.scalar_variogram_inference", 1),
        out: &request.out,
    };
    let node = ScalarVariogramAnalysisNode::new(
        &mut project.catalog,
        command.node_id()?,
        &input,
        &marks.window,
        &mark_id,
        &bins,
        &design,
        limits,
        project.memory_bytes,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run_and_publish(command, &node, native_runtime_provenance()?, |output| {
        node.encode_output(&output)
            .map_err(|error| MarklabError::Compute(error.to_string()))
    })
}

fn bins(edges: &[f64]) -> Result<Vec<ScalarVariogramBin>> {
    if edges.len() < 2 {
        return Err(MarklabError::Validation(
            "--lag-edges-um requires at least two edges".into(),
        ));
    }
    edges
        .windows(2)
        .map(|edge| {
            ScalarVariogramBin::new(edge[0], edge[1])
                .map_err(|error| MarklabError::Validation(error.to_string()))
        })
        .collect()
}
