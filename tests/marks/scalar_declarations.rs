use marklab::{
    marks::{
        BinaryMarkDeclaration, DeclaredScalarPatternInput, ProbabilityMarkDeclaration,
        ProbabilityThresholdComparator, ScalarMarkId,
    },
    MeasurementStatus,
};

use crate::support::declared_scalar::{
    binary_metadata, cell_id_text_bytes, probability_metadata, publish_record, threshold_metadata,
    Fixture, MARK_SCHEMA, THRESHOLD_SCHEMA,
};

pub(crate) const ROW_LIMIT: usize = 4;

pub(crate) fn independent_binary(
    fixture: &mut Fixture,
    content: &[u8],
    mark_id: &str,
    label: &str,
    status: MeasurementStatus,
) -> BinaryMarkDeclaration {
    let provenance = publish_record(
        fixture,
        content,
        MARK_SCHEMA,
        1,
        None,
        Vec::new(),
        binary_metadata(mark_id, label, status, "independent"),
    );
    BinaryMarkDeclaration::independent(
        ScalarMarkId::new(mark_id).expect("binary mark ID"),
        label,
        status,
        provenance,
    )
    .expect("independent binary declaration")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paired_declarations(
    fixture: &mut Fixture,
    prefix: &str,
    binary_mark_id: &str,
    label: &str,
    probability_mark_id: &str,
    status: MeasurementStatus,
    comparator: ProbabilityThresholdComparator,
    threshold: f32,
) -> (BinaryMarkDeclaration, ProbabilityMarkDeclaration) {
    let probability_content = format!("{prefix}-probability-provenance");
    let probability_provenance = publish_record(
        fixture,
        probability_content.as_bytes(),
        MARK_SCHEMA,
        1,
        None,
        Vec::new(),
        probability_metadata(probability_mark_id, status),
    );
    let probability = ProbabilityMarkDeclaration::new(
        ScalarMarkId::new(probability_mark_id).expect("probability mark ID"),
        status,
        probability_provenance,
    )
    .expect("probability declaration");
    let comparator_name = match comparator {
        ProbabilityThresholdComparator::GreaterThan => "greater_than",
        ProbabilityThresholdComparator::GreaterThanOrEqual => "greater_than_or_equal",
    };
    let threshold_content = format!("{prefix}-threshold-provenance");
    let threshold_provenance = publish_record(
        fixture,
        threshold_content.as_bytes(),
        THRESHOLD_SCHEMA,
        1,
        None,
        vec![probability_provenance],
        threshold_metadata(
            binary_mark_id,
            probability_mark_id,
            comparator_name,
            threshold,
        ),
    );
    let binary_content = format!("{prefix}-binary-provenance");
    let binary_provenance = publish_record(
        fixture,
        binary_content.as_bytes(),
        MARK_SCHEMA,
        1,
        None,
        vec![probability_provenance, threshold_provenance],
        binary_metadata(binary_mark_id, label, status, "thresholded"),
    );
    let binary = BinaryMarkDeclaration::thresholded(
        ScalarMarkId::new(binary_mark_id).expect("binary mark ID"),
        label,
        status,
        binary_provenance,
        probability.mark_id().clone(),
        comparator,
        threshold,
        Some(threshold_provenance),
    )
    .expect("thresholded binary declaration");
    (binary, probability)
}

pub(crate) fn scalar_input<'a>(
    project: &marklab::workflow::MarklabProject,
    pattern: &'a marklab::Pattern,
    cell_ids: &'a [marklab::CellId],
    slide_id: &marklab::SlideId,
    frame_id: &marklab::CoordinateFrameId,
    binary: BinaryMarkDeclaration,
    probability: Option<ProbabilityMarkDeclaration>,
) -> DeclaredScalarPatternInput<'a> {
    DeclaredScalarPatternInput::new(
        project,
        pattern,
        cell_ids,
        slide_id.clone(),
        frame_id.clone(),
        binary,
        probability,
        ROW_LIMIT,
        cell_id_text_bytes(cell_ids),
    )
    .expect("declared scalar input")
}
