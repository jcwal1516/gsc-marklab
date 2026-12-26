use std::str::FromStr;

use marklab::{
    embeddings::{
        CellEmbeddingRow, CellEmbeddingTable, CellEmbeddingTablePhysicalBindings, ExpectedCellSet,
    },
    workflow::{ArtifactId, ContentDigest},
    CellId,
};

pub(crate) fn artifact_id(label: &[u8]) -> ArtifactId {
    ArtifactId::from_str(&ContentDigest::from_bytes(label).to_string()).expect("artifact ID")
}

pub(crate) fn cell(value: &str) -> CellId {
    CellId::new(value).expect("cell ID")
}

pub(crate) struct TableLabels {
    pub(crate) expected: &'static [u8],
    pub(crate) provenance: &'static [u8],
    pub(crate) row_link: &'static [u8],
    pub(crate) row_link_logical: &'static [u8],
}

pub(crate) fn bound_table(
    dimension: u32,
    expected: &ExpectedCellSet,
    labels: TableLabels,
    rows: Vec<CellEmbeddingRow>,
    maximum_retained_bytes: usize,
) -> (CellEmbeddingTable, CellEmbeddingTablePhysicalBindings) {
    let expected_id = artifact_id(labels.expected);
    let provenance_id = artifact_id(labels.provenance);
    let row_link_digest = ContentDigest::from_bytes(labels.row_link_logical);
    let table = CellEmbeddingTable::from_rows(
        dimension,
        expected,
        expected_id,
        provenance_id,
        row_link_digest,
        rows,
        maximum_retained_bytes,
    )
    .expect("table");
    let bindings = CellEmbeddingTablePhysicalBindings::new(
        expected_id,
        provenance_id,
        artifact_id(labels.row_link),
        row_link_digest,
        table.qc_summary().logical_digest(),
    )
    .expect("bindings");
    (table, bindings)
}
