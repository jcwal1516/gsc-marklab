use std::{fs, path::Path};

use crate::{
    spatial::{InhomogeneousSpatialError, IsotropicSpatialError, TranslationSpatialError},
    workflow::{
        ArtifactRef, DurableProject, DurableProjectLimits, LocalArtifactStore, MarklabProject,
        NativeRuntimeProvenance, NodeError, NodeId, StoreId, WorkflowNode,
    },
    MarklabError, ObservationWindow2D, ObservationWindowLimits, Pattern, PatternLoader, Result,
    TumorMask,
};

use super::{
    project_output::write_output,
    project_runtime::{native_runtime_provenance, read_bounded_utf8, run_cached, source_artifact},
};

const SOURCE_CELLS_KIND: &str = "application/vnd.marklab.source.point-table;version=1";
const SOURCE_WINDOW_KIND: &str = "application/vnd.marklab.source.observation-window;version=1";

pub(super) struct PrepareRequest<'a> {
    pub project: &'a Path,
    pub cells: &'a Path,
    pub mask: &'a Path,
    pub memory_budget_mib: usize,
    pub store_id: &'static str,
    pub analysis: SpatialAnalysis,
    pub source_change_message: &'static str,
}

/// The analysis a command runs on the prepared pattern, which names the retained-byte limit
/// error reported when the cells exceed the memory budget while they load.
#[derive(Clone, Copy, Debug)]
pub(super) enum SpatialAnalysis {
    Isotropic,
    Translation,
    Inhomogeneous,
}

impl SpatialAnalysis {
    fn over_budget_message(self, required: usize, maximum: usize) -> String {
        match self {
            Self::Isotropic => {
                IsotropicSpatialError::RetainedByteLimitExceeded { required, maximum }.to_string()
            }
            Self::Translation => {
                TranslationSpatialError::RetainedByteLimitExceeded { required, maximum }.to_string()
            }
            Self::Inhomogeneous => {
                InhomogeneousSpatialError::RetainedByteLimitExceeded { required, maximum }
                    .to_string()
            }
        }
    }
}

pub(super) struct SpatialCommand<'a> {
    pub name: &'static str,
    pub schema: (&'static str, u32),
    pub out: &'a Path,
}

impl SpatialCommand<'_> {
    pub(super) fn node_id(&self) -> Result<NodeId> {
        NodeId::new(self.name).map_err(|error| MarklabError::Validation(error.to_string()))
    }
}

pub(super) struct SpatialProject {
    durable: DurableProject,
    pub catalog: MarklabProject,
    pub store: LocalArtifactStore,
    pub memory_bytes: usize,
}

pub(super) fn memory_budget_bytes(memory_budget_mib: usize) -> Result<usize> {
    let memory_bytes = memory_budget_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| MarklabError::Validation("--memory-budget-mib is too large".into()))?;
    if memory_bytes == 0 {
        return Err(MarklabError::Validation(
            "--memory-budget-mib must be positive".into(),
        ));
    }
    Ok(memory_bytes)
}

fn point_sources(cells: &Path, mask: &Path) -> Result<[ArtifactRef; 2]> {
    Ok([
        source_artifact(cells, SOURCE_CELLS_KIND)?,
        source_artifact(mask, SOURCE_WINDOW_KIND)?,
    ])
}

pub(super) fn prepare(
    request: PrepareRequest<'_>,
) -> Result<(SpatialProject, Pattern, ObservationWindow2D)> {
    let sources = point_sources(request.cells, request.mask)?;
    let memory_bytes = memory_budget_bytes(request.memory_budget_mib)?;
    let window_limits = ObservationWindowLimits::default();
    let window_text = read_bounded_utf8(request.mask, window_limits.maximum_input_bytes)?;
    let mask = TumorMask::from_geojson_str(&window_text)
        .map_err(|error| MarklabError::Geometry(error.to_string()))?;
    let pattern =
        load_cells_within_budget(&mask, request.cells, memory_bytes, |required, maximum| {
            request.analysis.over_budget_message(required, maximum)
        })?;
    let window = ObservationWindow2D::from_geojson_str(&window_text, window_limits)
        .map_err(|error| MarklabError::Geometry(error.to_string()))?;
    if sources != point_sources(request.cells, request.mask)? {
        return Err(MarklabError::Validation(
            request.source_change_message.into(),
        ));
    }
    let project = SpatialProject::open(request.project, request.store_id, memory_bytes)?;
    Ok((project, pattern, window))
}

impl SpatialProject {
    pub(super) fn open(project_path: &Path, store_id: &str, memory_bytes: usize) -> Result<Self> {
        let durable_limits = DurableProjectLimits::for_object_bytes(memory_bytes)
            .map_err(|error| MarklabError::Validation(error.to_string()))?;
        let durable = DurableProject::open_or_create(project_path, durable_limits)
            .map_err(|error| MarklabError::Compute(error.to_string()))?;
        let store_path = project_path.join(store_id);
        fs::create_dir_all(&store_path).map_err(|source| MarklabError::io(&store_path, source))?;
        let store = LocalArtifactStore::open(
            &store_path,
            StoreId::new(store_id).map_err(|error| MarklabError::Validation(error.to_string()))?,
        )
        .map_err(|error| MarklabError::Compute(error.to_string()))?;
        let project = MarklabProject::with_inline_artifact_limit(memory_bytes)
            .map_err(|error| MarklabError::Validation(error.to_string()))?;
        Ok(Self {
            durable,
            catalog: project,
            store,
            memory_bytes,
        })
    }

    /// The node and its encoder borrow the same input, region and configuration.
    pub(super) fn run<'a, I, R, C, N: WorkflowNode>(
        &mut self,
        command: SpatialCommand<'_>,
        input: &'a I,
        region: &'a R,
        config: &'a C,
        build: impl FnOnce(
            &mut MarklabProject,
            NodeId,
            &'a I,
            &'a R,
            &'a C,
        ) -> std::result::Result<N, NodeError>,
        encode: impl FnOnce(&N::Output, &'a I, &'a R, &'a C) -> std::io::Result<Box<[u8]>>,
    ) -> Result<()> {
        let id = command.node_id()?;
        let node = build(&mut self.catalog, id, input, region, config)
            .map_err(|error| MarklabError::Validation(error.to_string()))?;
        self.run_and_publish(command, &node, native_runtime_provenance()?, |output| {
            encode(&output, input, region, config)
                .map_err(|error| MarklabError::Compute(error.to_string()))
        })
    }

    /// Homogeneous nodes also register the source files and publish an owned result document.
    pub(super) fn run_with_sources<'a, C, N: WorkflowNode>(
        &mut self,
        command: SpatialCommand<'_>,
        (pattern, window): (&'a Pattern, &'a ObservationWindow2D),
        (cells, mask): (&Path, &Path),
        config: &'a C,
        build: impl FnOnce(
            &mut MarklabProject,
            NodeId,
            &'a Pattern,
            &'a ObservationWindow2D,
            &'a C,
            Vec<ArtifactRef>,
        ) -> std::result::Result<N, NodeError>,
        encode: impl FnOnce(N::Output) -> Result<String>,
    ) -> Result<()> {
        let runtime = native_runtime_provenance()?;
        let sources = point_sources(cells, mask)?;
        let id = command.node_id()?;
        let node = build(
            &mut self.catalog,
            id,
            pattern,
            window,
            config,
            sources.into(),
        )
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
        self.run_and_publish(command, &node, runtime, encode)
    }

    pub(super) fn run_and_publish<N: WorkflowNode, B: AsRef<[u8]>>(
        &mut self,
        command: SpatialCommand<'_>,
        node: &N,
        runtime: NativeRuntimeProvenance,
        encode: impl FnOnce(N::Output) -> Result<B>,
    ) -> Result<()> {
        run_cached(
            &mut self.durable,
            &mut self.catalog,
            node,
            self.memory_bytes,
            command.schema,
            runtime,
            Some(&self.store),
            |run| {
                let encoded = encode(run.output)?;
                write_output(
                    command.out,
                    encoded.as_ref(),
                    run.cache_status,
                    command.name,
                )
            },
        )
    }
}

/// Bytes every analysis retains for each kept cell at the least: its two coordinates.
const RETAINED_POINT_BYTES: usize = std::mem::size_of::<[f64; 2]>();

/// Load `cells`, stopping as soon as the coordinates of the cells kept so far exceed
/// `memory_bytes`. Each analysis built on a project preparation refuses a pattern whose
/// retained-byte estimate exceeds the budget, and that estimate includes those coordinates, so
/// the table is refused while it loads with the error `over_budget` gives for the analysis.
pub(super) fn load_cells_within_budget(
    mask: &TumorMask,
    cells: &Path,
    memory_bytes: usize,
    over_budget: impl Fn(usize, usize) -> String,
) -> Result<Pattern> {
    let admit = |retained: usize| {
        let required = retained.saturating_mul(RETAINED_POINT_BYTES);
        if required > memory_bytes {
            return Err(MarklabError::Compute(over_budget(required, memory_bytes)));
        }
        Ok(())
    };
    Ok(PatternLoader::new(mask).load_within(cells, &admit)?.pattern)
}
