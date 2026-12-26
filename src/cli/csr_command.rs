use std::path::{Path, PathBuf};

use crate::{
    geom::{mask::TumorMask, window::ObservationWindowLimits},
    workflow::{
        ArtifactRef, DurableProject, DurableProjectLimits, MarklabProject, NodeError, NodeId,
        NodeRun, WorkflowGraph, WorkflowNode,
    },
    MarklabError, ObservationWindow2D, Pattern, PatternLoader, Result,
};

use super::{
    project_runtime::{
        native_runtime_provenance, read_bounded_utf8, report_recovery, run_cached, scheduler,
        source_artifact,
    },
    spatial_project::memory_budget_bytes,
};

pub(super) const MAXIMUM_RADII: usize = 4_096;
const CELL_SOURCE_KIND: &str = "application/vnd.marklab.source.cell-table;version=1";
const WINDOW_SOURCE_KIND: &str = "application/vnd.marklab.source.observation-window;version=1";

#[derive(clap::Args, Debug)]
pub struct CsrSourceArgs {
    /// Cell table (CSV or Parquet).
    #[arg(long)]
    pub(super) cells: PathBuf,
    /// Tissue mask (GeoJSON).
    #[arg(long)]
    pub(super) mask: PathBuf,
    /// Output directory.
    #[arg(long)]
    pub(super) out: PathBuf,
    /// Largest distance evaluated, in µm.
    #[arg(long)]
    pub(super) r_max_um: f64,
    /// Number of distance steps up to --r-max-um.
    #[arg(long)]
    pub(super) r_steps: usize,
}

pub(super) struct CsrInput {
    pub(super) pattern: Pattern,
    pub(super) window: ObservationWindow2D,
    pub(super) memory_bytes: usize,
    pub(super) maximum_points: usize,
}

pub(super) struct PreparedCsr<C> {
    pub(super) input: CsrInput,
    pub(super) config: C,
}

impl CsrSourceArgs {
    pub(super) fn validate_radii(&self) -> Result<()> {
        if !self.r_max_um.is_finite() || self.r_max_um <= 0.0 {
            return Err(MarklabError::Validation(
                "--r-max-um must be finite and positive".into(),
            ));
        }
        if self.r_steps == 0 || self.r_steps > MAXIMUM_RADII {
            return Err(MarklabError::Validation(format!(
                "--r-steps must be in 1..={MAXIMUM_RADII}"
            )));
        }
        Ok(())
    }

    pub(super) fn radii_um(&self) -> Vec<f64> {
        (1..=self.r_steps)
            .map(|index| self.r_max_um * (index as f64 / self.r_steps as f64))
            .collect()
    }

    pub(super) fn load(
        &self,
        memory_budget_mib: usize,
        point_limit_exceeded: impl Fn(usize, usize) -> String,
    ) -> Result<CsrInput> {
        let memory_bytes = memory_budget_bytes(memory_budget_mib)?;
        let window_limits = ObservationWindowLimits::default();
        let window_text = read_bounded_utf8(&self.mask, window_limits.maximum_input_bytes)?;
        let window = ObservationWindow2D::from_geojson_str(&window_text, window_limits)
            .map_err(|error| MarklabError::Geometry(error.to_string()))?;
        let mask = TumorMask::from_geojson_str(&window_text)?;
        let maximum_points = (memory_bytes / (2 * std::mem::size_of::<f64>())).max(1);
        let admit = |observed: usize| {
            if observed > maximum_points {
                return Err(MarklabError::Compute(point_limit_exceeded(
                    observed,
                    maximum_points,
                )));
            }
            Ok(())
        };
        let pattern = PatternLoader::new(&mask).load_classical(&self.cells, &admit)?;
        Ok(CsrInput {
            pattern,
            window,
            memory_bytes,
            maximum_points,
        })
    }

    fn artifacts(&self) -> Result<Vec<ArtifactRef>> {
        Ok(vec![
            source_artifact(&self.cells, CELL_SOURCE_KIND)?,
            source_artifact(&self.mask, WINDOW_SOURCE_KIND)?,
        ])
    }
}

pub(super) fn run_in_memory<'a, C, N: WorkflowNode>(
    prepared: &'a PreparedCsr<C>,
    node_id: &str,
    build: impl FnOnce(
        &mut MarklabProject,
        NodeId,
        &'a Pattern,
        &'a ObservationWindow2D,
        &'a C,
    ) -> std::result::Result<N, NodeError>,
) -> Result<NodeRun<N::Output>> {
    let input = &prepared.input;
    let mut project = catalog(input.memory_bytes)?;
    let node = build(
        &mut project,
        parse_node_id(node_id)?,
        &input.pattern,
        &input.window,
        &prepared.config,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let graph = WorkflowGraph::new([node.spec().clone()])
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    scheduler(input.memory_bytes)?
        .run_single(&mut project, &graph, &node)
        .map_err(|error| MarklabError::Compute(error.to_string()))
}

/// Hash the sources before and after `prepare`, so the recorded identity is of the bytes loaded.
pub(super) fn prepare_with_sources<C>(
    source: &CsrSourceArgs,
    label: &str,
    prepare: impl FnOnce() -> Result<PreparedCsr<C>>,
) -> Result<(PreparedCsr<C>, Vec<ArtifactRef>)> {
    let before = source.artifacts()?;
    let prepared = prepare()?;
    let after = source.artifacts()?;
    if before != after {
        return Err(MarklabError::Validation(format!(
            "{label} source files changed while the durable input was prepared"
        )));
    }
    Ok((prepared, after))
}

pub(super) fn run_durable<'a, C, N: WorkflowNode>(
    project_path: &Path,
    prepared: &'a PreparedCsr<C>,
    sources: Vec<ArtifactRef>,
    node_id: &str,
    schema: (&str, u32),
    build: impl FnOnce(
        &mut MarklabProject,
        NodeId,
        &'a Pattern,
        &'a ObservationWindow2D,
        &'a C,
        Vec<ArtifactRef>,
    ) -> std::result::Result<N, NodeError>,
    publish: impl FnOnce(NodeRun<N::Output>) -> Result<()>,
) -> Result<()> {
    let input = &prepared.input;
    let runtime = native_runtime_provenance()?;
    let project_limits = DurableProjectLimits::for_object_bytes(input.memory_bytes)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let mut durable = DurableProject::open_or_create(project_path, project_limits)
        .map_err(|error| MarklabError::Compute(error.to_string()))?;
    report_recovery(&durable);

    let mut project = catalog(input.memory_bytes)?;
    let node = build(
        &mut project,
        parse_node_id(node_id)?,
        &input.pattern,
        &input.window,
        &prepared.config,
        sources,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    run_cached(
        &mut durable,
        &mut project,
        &node,
        input.memory_bytes,
        schema,
        runtime,
        None,
        publish,
    )
}

fn catalog(memory_bytes: usize) -> Result<MarklabProject> {
    MarklabProject::with_inline_artifact_limit(memory_bytes)
        .map_err(|error| MarklabError::Validation(error.to_string()))
}

fn parse_node_id(node_id: &str) -> Result<NodeId> {
    NodeId::new(node_id).map_err(|error| MarklabError::Validation(error.to_string()))
}
