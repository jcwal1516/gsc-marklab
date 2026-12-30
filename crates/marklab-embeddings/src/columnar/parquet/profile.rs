use std::sync::Arc;

use ::arrow::datatypes::{DataType, Field, Schema};
use marklab_parquet::{format::KeyValue, WriterProperties};

pub(super) use super::super::driver::{
    CELL_TABLE_METADATA_KEYS as METADATA_KEYS, CELL_TABLE_SCHEMA_ID as SCHEMA_ID,
};
use super::super::{
    driver::cell_table_metadata, CellEmbeddingTablePhysicalBindings, ColumnarError,
};

pub(super) const PARQUET_MAGIC: &[u8; 4] = b"PAR1";
pub(super) const TRAILER_BYTES: usize = 8;
pub(super) const MAXIMUM_FOOTER_BYTES: usize = 1024 * 1024;
pub(super) const MAXIMUM_PAGE_HEADER_BYTES: usize = 64 * 1024;
pub(super) const MAXIMUM_PAGE_BYTES: usize = 64 * 1024 * 1024;
pub(super) const MAXIMUM_APPLICATION_METADATA_BYTES: usize = 64 * 1024;
pub(super) const MAXIMUM_ROWS: usize = 100_000_000;
pub(super) const MAXIMUM_DIMENSION: u32 = 65_536;
pub(super) const ROW_GROUP_ROWS: usize = 8_192;
pub(super) const PUBLIC_BATCH_ROWS: usize = 8_192;
pub(super) const PAGE_ROWS: usize = 1_024;
pub(super) const PAGE_BYTES: usize = 1024 * 1024;

pub(super) const ENCODING_VERSION: &str = "marklab.parquet.embedding-table.v1";
pub(super) const CONTENT_KIND: &str = "application/vnd.marklab.cell-embedding-table.v1+parquet";
pub(super) const ROOT_NAME: &str = "marklab_cell_embedding_table";
/// Profile v1 pins the identity of the writer that defined it.
pub(super) const CREATED_BY: &str = "marklab-embeddings/0.1.0 parquet-56.2.1 profile-v1";

pub(super) fn embedding_schema(dimension: u32) -> Result<Schema, ColumnarError> {
    let length = i32::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?;
    Ok(Schema::new(vec![
        Field::new("cell_id", DataType::Utf8, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("element", DataType::Float32, false)),
                length,
            ),
            false,
        ),
        Field::new("embedding_status", DataType::Utf8, false),
    ]))
}

pub(super) fn metadata_entries(
    bindings: CellEmbeddingTablePhysicalBindings,
) -> Vec<(String, String)> {
    cell_table_metadata(ENCODING_VERSION, bindings)
}

pub(super) fn writer_properties(bindings: CellEmbeddingTablePhysicalBindings) -> WriterProperties {
    profile_properties(ROOT_NAME, metadata_entries(bindings))
}

pub(super) fn profile_properties(
    root: &str,
    metadata: impl IntoIterator<Item = (String, String)>,
) -> WriterProperties {
    WriterProperties {
        schema_root: root.to_owned(),
        created_by: CREATED_BY.to_owned(),
        key_value_metadata: metadata
            .into_iter()
            .map(|(key, value)| KeyValue::new(key, value))
            .collect(),
        arrow_schema: false,
        data_page_v2: true,
        dictionary: false,
        page_rows: PAGE_ROWS,
        page_bytes: PAGE_BYTES,
        row_group_rows: ROW_GROUP_ROWS,
    }
}
