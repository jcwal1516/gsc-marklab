use std::str::FromStr;

use marklab::{
    embeddings::{
        CellEmbeddingRowLink, CellEmbeddingRowLinkEntry, EmbeddingStatus, ExpectedCellSet,
    },
    workflow::{ArtifactId, ContentDigest},
    CellId, SlideId,
};

use super::slide_domain::{cell_hierarchy, slide_hierarchy};

fn artifact_id(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

fn cell(value: &str) -> CellId {
    CellId::new(value).expect("cell ID")
}

pub(crate) fn fixture() -> (ExpectedCellSet, CellEmbeddingRowLink) {
    let expected = ExpectedCellSet::new(
        "all.v1",
        vec![
            cell("cell-a"),
            cell("cell-b"),
            cell("cell-c"),
            cell("cell-d"),
        ],
    )
    .expect("expected cells");
    let row_link = CellEmbeddingRowLink::new(
        artifact_id(b"source-cells"),
        artifact_id(b"source-vectors"),
        artifact_id(b"expected"),
        artifact_id(b"identity-map"),
        artifact_id(b"converter"),
        &expected,
        &cell_hierarchy(&expected),
        vec![
            CellEmbeddingRowLinkEntry::present(cell("cell-a"), 2, 1),
            CellEmbeddingRowLinkEntry::missing_vector(cell("cell-b"), 0),
            CellEmbeddingRowLinkEntry::extraction_failed(cell("cell-c"), 3),
            CellEmbeddingRowLinkEntry::qc_rejected(cell("cell-d"), 1, 0),
        ],
        1024 * 1024,
    )
    .expect("row link");
    (expected, row_link)
}

pub(crate) fn fixture_with_statuses(
    selection_rule: &str,
    statuses: Vec<EmbeddingStatus>,
) -> (ExpectedCellSet, CellEmbeddingRowLink) {
    let cells = (0..statuses.len())
        .map(|index| cell(&format!("cell-{index:08}")))
        .collect::<Vec<_>>();
    let expected = ExpectedCellSet::new(selection_rule, cells.clone()).expect("expected cells");
    let hierarchy = slide_hierarchy(
        "patient-many",
        &SlideId::new("slide-many").expect("slide ID"),
        cells.iter().cloned(),
    );
    let mut embedding_rows = 0_u64..;
    let mut next_embedding_row = || embedding_rows.next().expect("embedding row");
    let entries = cells
        .into_iter()
        .zip(0_u64..)
        .zip(statuses)
        .map(|((cell, source_row), status)| match status {
            EmbeddingStatus::Present => {
                CellEmbeddingRowLinkEntry::present(cell, source_row, next_embedding_row())
            }
            EmbeddingStatus::MissingVector => {
                CellEmbeddingRowLinkEntry::missing_vector(cell, source_row)
            }
            EmbeddingStatus::ExtractionFailed => {
                CellEmbeddingRowLinkEntry::extraction_failed(cell, source_row)
            }
            EmbeddingStatus::QcRejected => {
                CellEmbeddingRowLinkEntry::qc_rejected(cell, source_row, next_embedding_row())
            }
        })
        .collect();
    let row_link = CellEmbeddingRowLink::new(
        artifact_id(b"source-cells-many"),
        artifact_id(b"source-vectors-many"),
        artifact_id(b"expected-many"),
        artifact_id(b"identity-map-many"),
        artifact_id(b"converter-many"),
        &expected,
        &hierarchy,
        entries,
        16 * 1024 * 1024,
    )
    .expect("row link");
    (expected, row_link)
}
