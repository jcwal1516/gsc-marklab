use crate::{
    categorical_pair_workflow,
    marks::{CategoricalPairAnalysisNode, CategoricalPairConfig},
    MarklabError, Result,
};

use super::{
    categorical_mark_project::{prepare, CategoricalAnalysis, PrepareRequest},
    spatial_args::{CompartmentPairArgs, LabelPermutationArgs},
    spatial_project::SpatialCommand,
};

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub pair: CompartmentPairArgs,
    #[command(flatten)]
    pub permutation: LabelPermutationArgs,
    /// Maximum number of pair evaluations across null replicates.
    #[arg(
        long = "max-null-pair-evaluations",
        value_name = "MAX_NULL_PAIR_EVALUATIONS"
    )]
    pub maximum_null_pair_evaluations: usize,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, marks) = prepare(PrepareRequest {
        source: &request.pair.source,
        memory_budget_mib: request.permutation.memory_budget_mib,
        store_id: "categorical-pair-store",
        analysis: CategoricalAnalysis::Pair,
    })?;
    let input = marks.input(&project.catalog)?;
    let limits = request.permutation.categorical_limits(
        marks.pattern.len(),
        request.pair.radii_um.len(),
        request.maximum_null_pair_evaluations,
        project.memory_bytes,
    )?;
    let config = CategoricalPairConfig::new(
        request.pair.radii_um,
        request.pair.source_level,
        request.pair.target_level,
        request.permutation.permutations,
        request.permutation.seed,
        request.permutation.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "categorical-pair",
            schema: ("marklab.categorical_pair", 2),
            out: &request.pair.source.out,
        },
        &input,
        &marks.window,
        &config,
        CategoricalPairAnalysisNode::new,
        |output, _, _, _| categorical_pair_workflow::encode_result(output),
    )
}
