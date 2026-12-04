use std::{collections::BTreeMap, fs, path::Path};

use crate::{
    geom::window::single_frame_registry,
    marks::{
        BinaryMarkDeclaration, CategoricalPairError, HistologicCompartmentMarkDeclaration,
        MarkTable, MissingnessPolicy, NucleusAreaUm2MarkDeclaration, ScalarMarkColumn,
        ScalarMarkId, ScalarMarkModality, ScalarMarkUnit,
    },
    scalar_mark::COMPARTMENT_MARK_ID,
    spatial::{
        CategoricalCrossPairCorrelationError, InhomogeneousCategoricalCrossPairCorrelationError,
    },
    workflow::{
        ArtifactDraft, ArtifactId, ArtifactRef, ArtifactSchema, DurableProject,
        DurableProjectLimits, LocalArtifactStore, MarklabProject, StoreId,
    },
    CohortHierarchy, CoordinateFrameId, HierarchyId, HierarchyNode, MarklabError,
    MeasurementStatus, ObservationWindow2D, ObservationWindowLimits, PatientId, Pattern,
    ReplicationRole, Result, SlideId, TumorMask,
};

pub(super) use super::project_output::write_output;
use super::project_runtime::{read_bounded_utf8, source_artifact};
use super::spatial_project::load_cells_within_budget;

const SOURCE_CELLS_KIND: &str = "application/vnd.marklab.source.categorical-cell-table;version=1";
const SOURCE_WINDOW_KIND: &str = "application/vnd.marklab.source.observation-window;version=1";
const MARK_SCHEMA: &str = "marklab.scalar_mark_provenance";
const FRAME_ID: &str = "categorical-pair-physical-xy-um";

pub(super) struct PrepareRequest<'a> {
    pub project: &'a Path,
    pub cells: &'a Path,
    pub mask: &'a Path,
    pub memory_budget_mib: usize,
    pub store_id: &'static str,
    pub analysis: CategoricalAnalysis,
}

/// The analysis a command runs on the prepared marks, which names the retained-byte limit
/// error reported when the cells exceed the memory budget while they load.
#[derive(Clone, Copy, Debug)]
pub(super) enum CategoricalAnalysis {
    Pair,
    CrossPairCorrelation,
    InhomogeneousCrossPairCorrelation,
    /// The scalar variogram. Its analysis bounds points, not retained bytes, so the load
    /// limit is worded here.
    ScalarVariogram,
}

impl CategoricalAnalysis {
    /// The error reported when the retained cells exceed the memory budget while they load.
    fn over_budget_message(self) -> fn(usize, usize) -> String {
        match self {
            Self::Pair => |required, maximum| {
                CategoricalPairError::RetainedByteLimitExceeded { required, maximum }.to_string()
            },
            Self::CrossPairCorrelation => |required, maximum| {
                CategoricalCrossPairCorrelationError::RetainedByteLimitExceeded {
                    required,
                    maximum,
                }
                .to_string()
            },
            Self::InhomogeneousCrossPairCorrelation => |required, maximum| {
                InhomogeneousCategoricalCrossPairCorrelationError::RetainedByteLimitExceeded {
                    required,
                    maximum,
                }
                .to_string()
            },
            Self::ScalarVariogram => |required, maximum| {
                format!("scalar variogram requires {required} retained bytes; maximum is {maximum}")
            },
        }
    }
}

pub(super) struct PreparedCategoricalMarkProject {
    pub durable: DurableProject,
    pub project: MarklabProject,
    pub store: LocalArtifactStore,
    pub pattern: Pattern,
    pub table: MarkTable,
    pub window: ObservationWindow2D,
    pub slide_id: SlideId,
    pub frame_id: CoordinateFrameId,
    pub memory_bytes: usize,
}

pub(super) fn prepare(request: PrepareRequest<'_>) -> Result<PreparedCategoricalMarkProject> {
    prepare_with_nucleus_area(request, false)
}

pub(super) fn prepare_nucleus_area(
    request: PrepareRequest<'_>,
) -> Result<PreparedCategoricalMarkProject> {
    prepare_with_nucleus_area(request, true)
}

fn prepare_with_nucleus_area(
    request: PrepareRequest<'_>,
    include_nucleus_area: bool,
) -> Result<PreparedCategoricalMarkProject> {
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
    let pattern = load_cells_within_budget(
        &mask,
        request.cells,
        memory_bytes,
        request.analysis.over_budget_message(),
    )?;
    let cell_ids = pattern
        .typed_cell_ids()?
        .ok_or_else(|| {
            MarklabError::Validation(
                "categorical mark workflow requires stable cell_id rows".into(),
            )
        })?
        .into_vec();
    let levels = pattern
        .categorical_stratum_levels
        .get(COMPARTMENT_MARK_ID)
        .ok_or_else(|| {
            MarklabError::Validation(
                "categorical mark workflow requires the histologic_compartment codebook".into(),
            )
        })?
        .to_vec();
    let codes = pattern
        .categorical_strata
        .get(COMPARTMENT_MARK_ID)
        .ok_or_else(|| {
            MarklabError::Validation(
                "categorical mark workflow requires histologic_compartment codes".into(),
            )
        })?
        .to_vec();
    let slide_id = SlideId::new(pattern.meta.slide_id.as_deref().ok_or_else(|| {
        MarklabError::Validation("categorical mark workflow slide_id is absent".into())
    })?)
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let patient_id = PatientId::new(&pattern.meta.case_id)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let frame_id = CoordinateFrameId::new(FRAME_ID)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let hierarchy = hierarchy(&cell_ids, patient_id, slide_id.clone())?;
    let registry = single_frame_registry(&frame_id)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let window = ObservationWindow2D::from_geojson_str(&window_text, window_limits)
        .map_err(|error| MarklabError::Geometry(error.to_string()))?;

    let cells_after = source_artifact(request.cells, SOURCE_CELLS_KIND)?;
    let window_after = source_artifact(request.mask, SOURCE_WINDOW_KIND)?;
    if cells_before != cells_after || window_before != window_after {
        return Err(MarklabError::Validation(
            "categorical mark source changed while its durable input was prepared".into(),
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
    let mut project = MarklabProject::with_inline_artifact_limit(memory_bytes)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project
        .install_hierarchy(hierarchy)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project
        .install_coordinate_registry(registry)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let source_identity = BTreeMap::from([
        ("cells_sha256".into(), cells_before.digest().to_string()),
        ("window_sha256".into(), window_before.digest().to_string()),
    ]);
    let binary_provenance = publish_record(
        &mut project,
        &store,
        "categorical-pair-binary-input",
        BTreeMap::from([
            ("mark_id".into(), "binary_mark".into()),
            ("mark_label".into(), "Imported binary mark".into()),
            ("measurement_status".into(), "imported_prediction".into()),
            ("origin".into(), "independent".into()),
            ("unit".into(), "unitless".into()),
            ("value_kind".into(), "binary".into()),
        ]),
        &source_identity,
    )?;
    let level_refs = levels.iter().map(String::as_str).collect::<Vec<_>>();
    let categorical_provenance = publish_record(
        &mut project,
        &store,
        "categorical-pair-histologic-compartment",
        BTreeMap::from([
            (
                "levels_digest".into(),
                crate::workflow::ContentDigest::from_framed(
                    level_refs.iter().map(|level| level.as_bytes()),
                )
                .to_string(),
            ),
            ("levels_count".into(), levels.len().to_string()),
            ("mark_id".into(), COMPARTMENT_MARK_ID.into()),
            ("mark_label".into(), "Histologic compartment".into()),
            ("measurement_status".into(), "morphology_prediction".into()),
            ("modality".into(), "histology".into()),
            ("unit".into(), "categorical".into()),
            ("value_kind".into(), "categorical".into()),
        ]),
        &source_identity,
    )?;
    let mut columns = vec![
        ScalarMarkColumn::binary(
            BinaryMarkDeclaration::independent(
                ScalarMarkId::new("binary_mark")
                    .map_err(|error| MarklabError::Validation(error.to_string()))?,
                "Imported binary mark",
                MeasurementStatus::ImportedPrediction,
                binary_provenance,
            )
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
            ScalarMarkModality::Histology,
            ScalarMarkUnit::Unitless,
            MissingnessPolicy::NotPermitted,
            pattern.mark.clone(),
        )
        .map_err(|error| MarklabError::Validation(error.to_string()))?,
        ScalarMarkColumn::histologic_compartment(
            HistologicCompartmentMarkDeclaration::new(
                levels,
                MeasurementStatus::MorphologyPrediction,
                categorical_provenance,
            )
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
            ScalarMarkModality::Histology,
            ScalarMarkUnit::Categorical,
            MissingnessPolicy::NotPermitted,
            codes,
        )
        .map_err(|error| MarklabError::Validation(error.to_string()))?,
    ];
    if include_nucleus_area {
        let area_values = pattern.nucleus_area_um2.clone().ok_or_else(|| {
            MarklabError::Validation(
                "scalar variogram workflow requires finite nucleus_area_um2 rows".into(),
            )
        })?;
        let area_provenance = publish_record(
            &mut project,
            &store,
            "scalar-variogram-nucleus-area-input",
            BTreeMap::from([
                ("mark_id".into(), "nucleus_area_um2".into()),
                ("mark_label".into(), "Nucleus area".into()),
                ("measurement_status".into(), "morphology_prediction".into()),
                ("modality".into(), "morphology".into()),
                ("unit".into(), "square_micrometer".into()),
                ("value_kind".into(), "continuous".into()),
            ]),
            &source_identity,
        )?;
        columns.push(
            ScalarMarkColumn::continuous(
                NucleusAreaUm2MarkDeclaration::new(
                    MeasurementStatus::MorphologyPrediction,
                    area_provenance,
                )
                .map_err(|error| MarklabError::Validation(error.to_string()))?,
                ScalarMarkModality::Morphology,
                ScalarMarkUnit::SquareMicrometer,
                MissingnessPolicy::NotPermitted,
                area_values,
            )
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
        );
    }
    let table = MarkTable::new(
        cell_ids.clone(),
        columns,
        pattern.len(),
        cell_ids.iter().map(|id| id.as_str().len()).sum(),
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let window = window
        .with_coordinate_frame(
            project
                .coordinate_registry()
                .ok_or_else(|| MarklabError::Validation("coordinate registry is absent".into()))?,
            frame_id.clone(),
        )
        .map_err(|error| MarklabError::Geometry(error.to_string()))?;
    Ok(PreparedCategoricalMarkProject {
        durable,
        project,
        store,
        pattern,
        table,
        window,
        slide_id,
        frame_id,
        memory_bytes,
    })
}

fn hierarchy(
    cell_ids: &[crate::CellId],
    patient_id: PatientId,
    slide_id: SlideId,
) -> Result<CohortHierarchy> {
    let patient = HierarchyId::from(patient_id);
    let slide = HierarchyId::from(slide_id);
    let mut nodes = vec![
        HierarchyNode::new(patient.clone(), None, ReplicationRole::BiologicalUnit),
        HierarchyNode::new(
            slide.clone(),
            None,
            ReplicationRole::TechnicalReplicate {
                biological_source: patient,
            },
        ),
    ];
    nodes.extend(cell_ids.iter().cloned().map(|cell_id| {
        HierarchyNode::new(
            HierarchyId::from(cell_id),
            Some(slide.clone()),
            ReplicationRole::Structural,
        )
    }));
    CohortHierarchy::new(nodes, Vec::new())
        .map_err(|error| MarklabError::Validation(error.to_string()))
}

fn publish_record(
    project: &mut MarklabProject,
    store: &LocalArtifactStore,
    role: &str,
    metadata: BTreeMap<String, String>,
    source_identity: &BTreeMap<String, String>,
) -> Result<ArtifactId> {
    let bytes = serde_json::to_vec(&serde_json::json!({
        "role": role,
        "source_identity": source_identity,
    }))
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let draft = ArtifactDraft::new(
        ArtifactRef::from_bytes("application/json", &bytes)
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
        ArtifactSchema::new(MARK_SCHEMA, 1)
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
        None,
        Vec::new(),
        metadata,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let record = store
        .publish_new_send(&draft, |writer| writer.write_all(&bytes))
        .map_err(|error| MarklabError::Compute(error.to_string()))?
        .into_record();
    let id = record.id();
    project
        .register_artifact(record)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    Ok(id)
}
