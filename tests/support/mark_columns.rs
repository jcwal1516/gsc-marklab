//! Builds the inputs of the declared-scalar tests from a `Fixture`. Each column function first
//! publishes the column's provenance record, whose content is `label`.

use marklab::{
    marks::{
        BinaryMarkDeclaration, DeclaredScalarPatternInput, HistologicCompartmentMarkDeclaration,
        MarkTable, MissingnessPolicy, NucleusAreaUm2MarkDeclaration, ProbabilityMarkDeclaration,
        ProbabilitySimplexMarkDeclaration, ScalarMarkColumn, ScalarMarkId, ScalarMarkModality,
        ScalarMarkUnit,
    },
    workflow::{ArtifactId, ContentDigest},
    MeasurementStatus, ObservationWindow2D, ObservationWindowLimits, Pattern,
};
use std::collections::BTreeMap;

use super::declared_scalar::{
    binary_metadata, cell_id_text_bytes, histologic_compartment_metadata,
    nucleus_area_um2_metadata, probability_metadata, publish_record, Fixture, MARK_SCHEMA,
};

/// Publish a mark provenance record without dependencies.
pub(crate) fn publish_mark(
    fixture: &mut Fixture,
    label: &[u8],
    metadata: BTreeMap<String, String>,
) -> ArtifactId {
    publish_record(fixture, label, MARK_SCHEMA, 1, None, Vec::new(), metadata)
}

/// The measured, independent "MMR loss" marks of `fixture.pattern`.
pub(crate) fn mmr_loss_column(fixture: &mut Fixture, label: &[u8]) -> ScalarMarkColumn {
    let status = MeasurementStatus::Measured;
    let metadata = binary_metadata("mmr_loss", "MMR loss", status, "independent");
    let provenance = publish_mark(fixture, label, metadata);
    ScalarMarkColumn::binary(
        BinaryMarkDeclaration::independent(
            ScalarMarkId::new("mmr_loss").expect("binary ID"),
            "MMR loss",
            status,
            provenance,
        )
        .expect("binary declaration"),
        ScalarMarkModality::Immunohistochemistry,
        ScalarMarkUnit::Unitless,
        MissingnessPolicy::NotPermitted,
        fixture.pattern.mark.clone(),
    )
    .expect("binary column")
}

pub(crate) fn nucleus_area_column(
    fixture: &mut Fixture,
    label: &[u8],
    areas: &[f32],
) -> ScalarMarkColumn {
    let status = MeasurementStatus::Measured;
    let provenance = publish_mark(fixture, label, nucleus_area_um2_metadata(status));
    ScalarMarkColumn::continuous(
        NucleusAreaUm2MarkDeclaration::new(status, provenance).expect("area declaration"),
        ScalarMarkModality::Morphology,
        ScalarMarkUnit::SquareMicrometer,
        MissingnessPolicy::NotPermitted,
        areas,
    )
    .expect("area column")
}

pub(crate) fn compartment_column(
    fixture: &mut Fixture,
    label: &[u8],
    status: MeasurementStatus,
    levels: &[&str],
    codes: &[u32],
) -> ScalarMarkColumn {
    let metadata = histologic_compartment_metadata(status, levels);
    let provenance = publish_mark(fixture, label, metadata);
    ScalarMarkColumn::histologic_compartment(
        HistologicCompartmentMarkDeclaration::new(
            levels.iter().map(|level| (*level).into()).collect(),
            status,
            provenance,
        )
        .expect("compartment declaration"),
        ScalarMarkModality::Histology,
        ScalarMarkUnit::Categorical,
        MissingnessPolicy::NotPermitted,
        codes,
    )
    .expect("compartment column")
}

pub(crate) fn probability_column(
    fixture: &mut Fixture,
    label: &[u8],
    mark_id: &str,
    status: MeasurementStatus,
    modality: ScalarMarkModality,
    probabilities: &[f32],
) -> ScalarMarkColumn {
    let provenance = publish_mark(fixture, label, probability_metadata(mark_id, status));
    ScalarMarkColumn::probability(
        ProbabilityMarkDeclaration::new(
            ScalarMarkId::new(mark_id).expect("probability ID"),
            status,
            provenance,
        )
        .expect("probability declaration"),
        modality,
        ScalarMarkUnit::Unitless,
        MissingnessPolicy::NotPermitted,
        probabilities,
    )
    .expect("probability column")
}

pub(crate) fn simplex_column(
    fixture: &mut Fixture,
    label: &[u8],
    mark_id: &ScalarMarkId,
    mark_label: &str,
    levels: &[&str],
    rows: Vec<Vec<f32>>,
) -> ScalarMarkColumn {
    let digest = ContentDigest::from_framed(levels.iter().map(|level| level.as_bytes()));
    let metadata = BTreeMap::from([
        ("levels_count".into(), levels.len().to_string()),
        ("levels_digest".into(), digest.to_string()),
        ("mark_id".into(), mark_id.as_str().into()),
        ("mark_label".into(), mark_label.into()),
        ("measurement_status".into(), "morphology_prediction".into()),
        ("modality".into(), "morphology".into()),
        ("unit".into(), "probability_simplex".into()),
        ("value_kind".into(), "probability_simplex".into()),
    ]);
    let provenance = publish_mark(fixture, label, metadata);
    ScalarMarkColumn::probability_simplex(
        ProbabilitySimplexMarkDeclaration::new(
            mark_id.clone(),
            mark_label,
            levels.iter().map(|level| (*level).into()).collect(),
            MeasurementStatus::MorphologyPrediction,
            provenance,
        )
        .expect("simplex declaration"),
        ScalarMarkModality::Morphology,
        ScalarMarkUnit::ProbabilitySimplex,
        MissingnessPolicy::NotPermitted,
        rows,
    )
    .expect("simplex column")
}

pub(crate) fn mark_table(fixture: &Fixture, columns: Vec<ScalarMarkColumn>) -> MarkTable {
    MarkTable::new(
        fixture.cell_ids.clone(),
        columns,
        fixture.cell_ids.len(),
        cell_id_text_bytes(&fixture.cell_ids),
    )
    .expect("mark table")
}

/// Declare `pattern` and `table` on the slide and frame of `fixture`.
#[track_caller]
pub(crate) fn declared_input<'a>(
    fixture: &Fixture,
    pattern: &'a Pattern,
    table: &'a MarkTable,
) -> DeclaredScalarPatternInput<'a> {
    DeclaredScalarPatternInput::from_mark_table(
        &fixture.project,
        pattern,
        table,
        fixture.slide_id.clone(),
        fixture.frame_id.clone(),
    )
    .expect("declared input")
}

/// The GeoJSON window bound to the coordinate frame of `fixture`.
pub(crate) fn framed_window(fixture: &Fixture, geojson: &str) -> ObservationWindow2D {
    ObservationWindow2D::from_geojson_str(geojson, ObservationWindowLimits::default())
        .expect("window")
        .with_coordinate_frame(
            fixture.project.coordinate_registry().expect("registry"),
            fixture.frame_id.clone(),
        )
        .expect("framed window")
}
