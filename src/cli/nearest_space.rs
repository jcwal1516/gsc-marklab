use std::path::PathBuf;

use crate::{
    output::{require_new_or_empty_directory, NearestSpaceOutputContext, NearestSpaceOutputWriter},
    spatial::{
        NearestSpaceAnalysisNode, NearestSpaceConfig, NearestSpaceError, NearestSpaceLimits,
    },
    MarklabError, Result,
};

use super::{
    csr_command::{prepare_with_sources, run_durable, run_in_memory, PreparedCsr, MAXIMUM_RADII},
    NearestSpaceRequest,
};

const NODE_ID: &str = "nearest-space-analysis";

pub(super) fn run(request: NearestSpaceRequest) -> Result<()> {
    require_new_or_empty_directory(&request.source.out)?;
    let prepared = prepare(&request)?;
    let run = run_in_memory(&prepared, NODE_ID, NearestSpaceAnalysisNode::new)?;
    write_output(&request, "nearest-space", run)
}

pub(super) fn run_project(project_path: PathBuf, request: NearestSpaceRequest) -> Result<()> {
    require_new_or_empty_directory(&request.source.out)?;
    let (prepared, sources) =
        prepare_with_sources(&request.source, "nearest-space", || prepare(&request))?;
    run_durable(
        &project_path,
        &prepared,
        sources,
        NODE_ID,
        ("marklab.nearest_space", 1),
        NearestSpaceAnalysisNode::new_with_sources,
        |run| write_output(&request, "project nearest-space", run),
    )
}

fn prepare(request: &NearestSpaceRequest) -> Result<PreparedCsr<NearestSpaceConfig>> {
    validate_request(request)?;
    let input = request
        .source
        .load(request.memory_budget_mib, |observed, maximum| {
            NearestSpaceError::PointLimitExceeded { observed, maximum }.to_string()
        })?;
    let maximum_probes = request
        .probe_grid_x
        .checked_mul(request.probe_grid_y)
        .ok_or_else(|| MarklabError::Validation("probe grid is too large".into()))?;
    let limits = NearestSpaceLimits {
        maximum_points: input.maximum_points,
        maximum_radii: MAXIMUM_RADII,
        maximum_probes,
        maximum_nearest_queries: request.maximum_nearest_queries,
        maximum_csr_draws: request.maximum_csr_draws,
        maximum_retained_bytes: input.memory_bytes,
    }
    .checked()
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = NearestSpaceConfig::new(
        request.source.radii_um(),
        [request.probe_grid_x, request.probe_grid_y],
        request.simulations,
        request.seed,
        request.alpha,
        request.j_denominator_epsilon,
        limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    Ok(PreparedCsr { input, config })
}

fn validate_request(request: &NearestSpaceRequest) -> Result<()> {
    request.source.validate_radii()?;
    if request.probe_grid_x == 0
        || request.probe_grid_y == 0
        || request.memory_budget_mib == 0
        || request.maximum_nearest_queries == 0
        || request.maximum_csr_draws == 0
    {
        return Err(MarklabError::Validation(
            "nearest-space probe, memory, query, and CSR-draw limits must be positive".into(),
        ));
    }
    Ok(())
}

fn write_output(
    request: &NearestSpaceRequest,
    command: &'static str,
    run: crate::workflow::NodeRun<crate::spatial::NearestSpaceResult>,
) -> Result<()> {
    NearestSpaceOutputWriter::write(
        &run.output,
        &request.source.out,
        NearestSpaceOutputContext {
            command,
            cells: request.source.cells.clone(),
            mask: request.source.mask.clone(),
            memory_budget_mib: request.memory_budget_mib,
            cache_key: run.cache_key,
            cache_status: run.cache_status,
            output_artifact: run.artifact,
        },
    )
}
