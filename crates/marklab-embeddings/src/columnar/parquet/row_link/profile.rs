use arrow::datatypes::Schema;
use parquet::file::{metadata::KeyValue, properties::WriterProperties};

use crate::{
    columnar::{driver::row_link_metadata, logical::arrow_fields},
    multiscale::physical::SpatialPhysicalEncoding,
    CellEmbeddingRowLink, CellEmbeddingRowLinkEntry,
};

use super::super::profile::writer_properties_with_metadata;

pub(in crate::columnar::parquet) const ROOT_NAME: &str = "marklab_cell_embedding_row_link";

pub(in crate::columnar::parquet) fn row_link_schema() -> Schema {
    Schema::new(arrow_fields::<CellEmbeddingRowLinkEntry>())
}

pub(in crate::columnar::parquet) fn writer_properties(
    row_link: &CellEmbeddingRowLink,
) -> WriterProperties {
    let metadata = row_link_metadata(row_link, SpatialPhysicalEncoding::Parquet)
        .into_iter()
        .map(|(key, value)| KeyValue::new(key, Some(value)))
        .collect();
    writer_properties_with_metadata(metadata)
}
