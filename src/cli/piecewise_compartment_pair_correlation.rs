use crate::{
    inhomogeneous_spatial::compartment_g_workflow::encode_piecewise_compartment_pair_correlation_result,
    spatial::{
        PiecewiseCompartmentPairCorrelationAnalysisNode, PiecewiseCompartmentPairCorrelationConfig,
    },
    MarklabError, Result,
};

use super::{
    piecewise_compartment_spatial::{prepare, PiecewiseNullArgs, PiecewiseSourceArgs},
    spatial_project::SpatialCommand,
};

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub source: PiecewiseSourceArgs,
    /// Pair-correlation kernel bandwidth in µm.
    #[arg(long)]
    pub pair_bandwidth_um: f64,
    #[command(flatten)]
    pub null: PiecewiseNullArgs,
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, pattern, partition) = prepare(
        &request.source,
        &request.null,
        "piecewise-compartment-pair-correlation-store",
    )?;
    let base = request
        .null
        .config(request.source.radii_um, pattern.len(), project.memory_bytes)?;
    let config = PiecewiseCompartmentPairCorrelationConfig::new(base, request.pair_bandwidth_um)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "piecewise-compartment-pair-correlation",
            schema: ("marklab.piecewise_compartment_pair_correlation", 1),
            out: &request.source.out,
        },
        &pattern,
        &partition,
        &config,
        PiecewiseCompartmentPairCorrelationAnalysisNode::new,
        encode_piecewise_compartment_pair_correlation_result,
    )
}
