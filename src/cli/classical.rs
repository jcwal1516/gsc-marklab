use std::path::PathBuf;

use crate::{
    output::{require_new_or_empty_directory, ClassicalOutputContext, ClassicalOutputWriter},
    spatial::{
        ClassicalSpatialAnalysisNode, ClassicalSpatialConfig, ClassicalSpatialError,
        ClassicalSpatialLimits,
    },
    MarklabError, Result,
};

use super::{
    csr_command::{prepare_with_sources, run_durable, run_in_memory, PreparedCsr, MAXIMUM_RADII},
    ClassicalRequest,
};

const NODE_ID: &str = "classical-spatial-analysis";

pub(super) fn run(request: ClassicalRequest) -> Result<()> {
    require_new_or_empty_directory(&request.source.out)?;
    let prepared = prepare(&request)?;
    let run = run_in_memory(&prepared, NODE_ID, ClassicalSpatialAnalysisNode::new)?;
    write_output(&request, "classical", run)
}

pub(super) fn run_project(project_path: PathBuf, request: ClassicalRequest) -> Result<()> {
    require_new_or_empty_directory(&request.source.out)?;
    let (prepared, sources) =
        prepare_with_sources(&request.source, "classical", || prepare(&request))?;
    run_durable(
        &project_path,
        &prepared,
        sources,
        NODE_ID,
        ("marklab.classical_spatial", 1),
        ClassicalSpatialAnalysisNode::new_with_sources,
        |run| write_output(&request, "project classical", run),
    )
}

fn prepare(request: &ClassicalRequest) -> Result<PreparedCsr<ClassicalSpatialConfig>> {
    validate_request(request)?;
    let input = request
        .source
        .load(request.memory_budget_mib, |observed, maximum| {
            ClassicalSpatialError::PointLimitExceeded { observed, maximum }.to_string()
        })?;
    let limits = ClassicalSpatialLimits {
        maximum_points: input.maximum_points,
        maximum_radii: MAXIMUM_RADII,
        maximum_pair_visits: request.maximum_pair_visits,
        maximum_csr_draws: request.maximum_csr_draws,
        maximum_retained_bytes: input.memory_bytes,
    }
    .checked()
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = ClassicalSpatialConfig::new(
        request.source.radii_um(),
        request.simulations,
        request.seed,
        request.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;

    Ok(PreparedCsr { input, config })
}

fn write_output(
    request: &ClassicalRequest,
    command: &'static str,
    run: crate::workflow::NodeRun<crate::spatial::ClassicalSpatialResult>,
) -> Result<()> {
    ClassicalOutputWriter::write(
        &run.output,
        &request.source.out,
        ClassicalOutputContext {
            command,
            cells: request.source.cells.clone(),
            mask: request.source.mask.clone(),
            r_max_um: request.source.r_max_um,
            r_steps: request.source.r_steps,
            memory_budget_mib: request.memory_budget_mib,
            maximum_pair_visits: request.maximum_pair_visits,
            maximum_csr_draws: request.maximum_csr_draws,
            cache_key: run.cache_key,
            cache_status: run.cache_status,
            output_artifact: run.artifact,
        },
    )
}

fn validate_request(request: &ClassicalRequest) -> Result<()> {
    request.source.validate_radii()?;
    if request.simulations == 0
        || !request.alpha.is_finite()
        || request.alpha <= 0.0
        || request.alpha >= 1.0
        || (request.simulations.saturating_add(1) as f64) * request.alpha < 1.0
    {
        return Err(MarklabError::Validation(
            "--simulations must be positive, --alpha must be in (0, 1), and (simulations + 1) * alpha must be at least one".into(),
        ));
    }
    if request.memory_budget_mib == 0
        || request.maximum_pair_visits == 0
        || request.maximum_csr_draws == 0
    {
        return Err(MarklabError::Validation(
            "classical memory, pair-visit, and CSR-draw limits must be positive".into(),
        ));
    }
    Ok(())
}
