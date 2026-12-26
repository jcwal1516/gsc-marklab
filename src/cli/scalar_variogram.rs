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
    spatial_args::{LabelPermutationArgs, ProjectSourceArgs},
    spatial_project::SpatialCommand,
};

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub source: ProjectSourceArgs,
    /// Distance-bin edges in micrometers.
    #[arg(long, value_delimiter = ',')]
    pub lag_edges_um: Vec<f64>,
    /// Permute marks within histologic compartments.
    #[arg(long)]
    pub condition_by_histologic_compartment: bool,
    #[command(flatten)]
    pub permutation: LabelPermutationArgs,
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
        source: &request.source,
        memory_budget_mib: request.permutation.memory_budget_mib,
        store_id: "scalar-variogram-store",
        analysis: CategoricalAnalysis::ScalarVariogram,
    })?;
    let input = marks.input(&project.catalog)?;
    let permutation = &request.permutation;
    let design = if request.condition_by_histologic_compartment {
        ScalarVariogramInferenceDesign::histologic_compartment_random_labeling(
            permutation.permutations,
            permutation.seed,
            permutation.alpha,
        )
    } else {
        ScalarVariogramInferenceDesign::random_labeling(
            permutation.permutations,
            permutation.seed,
            permutation.alpha,
        )
    }
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let limits = ScalarVariogramInferenceLimits::new(
        marks.pattern.len(),
        permutation.maximum_pair_visits,
        request.maximum_permutation_pair_evaluations,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let mark_id = ScalarMarkId::new("nucleus_area_um2")
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let command = SpatialCommand {
        name: "scalar-variogram",
        schema: ("marklab.scalar_variogram_inference", 1),
        out: &request.source.out,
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
