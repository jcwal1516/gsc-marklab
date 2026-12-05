use std::collections::HashMap;

use arrow::datatypes::Schema;

use crate::{
    columnar::{
        arrow::columns::{validate_fields, validate_schema_features, validate_schema_metadata},
        driver::row_link_metadata,
        logical::arrow_fields,
        ColumnarError,
    },
    multiscale::physical::SpatialPhysicalEncoding,
    CellEmbeddingRowLink, CellEmbeddingRowLinkEntry,
};

pub(super) fn row_link_schema(row_link: &CellEmbeddingRowLink) -> Result<Schema, ColumnarError> {
    Ok(Schema::new_with_metadata(
        arrow_fields::<CellEmbeddingRowLinkEntry>(),
        row_link_metadata(row_link, SpatialPhysicalEncoding::Arrow)
            .into_iter()
            .collect::<HashMap<_, _>>(),
    ))
}

pub(super) fn validate_flatbuffer_schema(
    schema: arrow_ipc::Schema<'_>,
    row_link: &CellEmbeddingRowLink,
) -> Result<(), ColumnarError> {
    validate_schema_features(schema)?;
    validate_schema_metadata(
        schema,
        &row_link_metadata(row_link, SpatialPhysicalEncoding::Arrow),
    )?;
    validate_fields::<CellEmbeddingRowLinkEntry>(schema)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use marklab_data::{
        CellId, CohortHierarchy, HierarchyId, HierarchyNode, PatientId, ReplicationRole, SlideId,
    };
    use marklab_project::{ArtifactId, ContentDigest};

    use crate::{CellEmbeddingRowLink, CellEmbeddingRowLinkEntry, ExpectedCellSet};

    use crate::columnar::{
        arrow::columns::{validate_optional_bitmap, BitmapPadding},
        ArrowIpcFailure, ColumnarError,
    };

    fn artifact_id(label: &[u8]) -> ArtifactId {
        ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
    }

    #[test]
    fn nullable_bitmap_may_be_empty_only_for_rows_without_missing_vectors() {
        let cells = vec![
            CellId::new("cell-a").expect("cell"),
            CellId::new("cell-b").expect("cell"),
        ];
        let expected = ExpectedCellSet::new("bitmap.v1", cells.clone()).expect("expected");
        let patient = HierarchyId::from(PatientId::new("patient").expect("patient"));
        let slide = HierarchyId::from(SlideId::new("slide").expect("slide"));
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
        nodes.extend(cells.iter().cloned().map(|cell_id| {
            HierarchyNode::new(
                HierarchyId::from(cell_id),
                Some(slide.clone()),
                ReplicationRole::Structural,
            )
        }));
        let hierarchy = CohortHierarchy::new(nodes, Vec::new()).expect("hierarchy");
        let row_link = CellEmbeddingRowLink::new(
            artifact_id(b"source-cells"),
            artifact_id(b"source-vectors"),
            artifact_id(b"expected"),
            artifact_id(b"identity-map"),
            artifact_id(b"converter"),
            &expected,
            &hierarchy,
            vec![
                CellEmbeddingRowLinkEntry::present(cells[0].clone(), 0, 0),
                CellEmbeddingRowLinkEntry::missing_vector(cells[1].clone(), 1),
            ],
            1024 * 1024,
        )
        .expect("row link");

        let present = |row: usize| row_link.entries()[row].source_embedding_row().is_some();
        // Arrow 60 writes no bitmap for a batch without nulls.
        validate_optional_bitmap(&[], 1, present, BitmapPadding::Clear)
            .expect("present row without bitmap");
        validate_optional_bitmap(&[0b01], 2, present, BitmapPadding::Clear)
            .expect("mixed rows with bitmap");
        assert!(matches!(
            validate_optional_bitmap(&[], 2, present, BitmapPadding::Clear),
            Err(ColumnarError::Arrow {
                reason: ArrowIpcFailure::InvalidBuffers,
            })
        ));
    }
}
