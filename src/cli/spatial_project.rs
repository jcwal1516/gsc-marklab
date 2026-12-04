use std::{fs, path::Path};

use crate::{
    spatial::{InhomogeneousSpatialError, IsotropicSpatialError, TranslationSpatialError},
    workflow::{DurableProject, DurableProjectLimits, LocalArtifactStore, MarklabProject, StoreId},
    MarklabError, ObservationWindow2D, ObservationWindowLimits, Pattern, PatternLoader, Result,
    TumorMask,
};

pub(super) use super::project_output::write_output;
use super::project_runtime::{read_bounded_utf8, source_artifact};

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

pub(super) struct PreparedSpatialProject {
    pub durable: DurableProject,
    pub project: MarklabProject,
    pub store: LocalArtifactStore,
    pub pattern: Pattern,
    pub window: ObservationWindow2D,
    pub memory_bytes: usize,
}

pub(super) fn prepare(request: PrepareRequest<'_>) -> Result<PreparedSpatialProject> {
    let cells_before = source_artifact(request.cells, SOURCE_CELLS_KIND)?;
    let window_before = source_artifact(request.mask, SOURCE_WINDOW_KIND)?;
    let memory_bytes = request
        .memory_budget_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| MarklabError::Validation("--memory-budget-mib is too large".into()))?;
    if memory_bytes == 0 {
        return Err(MarklabError::Validation(
            "--memory-budget-mib must be positive".into(),
        ));
    }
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
    let cells_after = source_artifact(request.cells, SOURCE_CELLS_KIND)?;
    let window_after = source_artifact(request.mask, SOURCE_WINDOW_KIND)?;
    if cells_before != cells_after || window_before != window_after {
        return Err(MarklabError::Validation(
            request.source_change_message.into(),
        ));
    }
    let durable_limits = DurableProjectLimits::for_object_bytes(memory_bytes)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let durable = DurableProject::open_or_create(request.project, durable_limits)
        .map_err(|error| MarklabError::Compute(error.to_string()))?;
    let store_path = request.project.join(request.store_id);
    fs::create_dir_all(&store_path).map_err(|source| MarklabError::io(&store_path, source))?;
    let store = LocalArtifactStore::open(
        &store_path,
        StoreId::new(request.store_id)
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
    )
    .map_err(|error| MarklabError::Compute(error.to_string()))?;
    let project = MarklabProject::with_inline_artifact_limit(memory_bytes)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    Ok(PreparedSpatialProject {
        durable,
        project,
        store,
        pattern,
        window,
        memory_bytes,
    })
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
