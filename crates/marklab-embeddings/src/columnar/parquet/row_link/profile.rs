use arrow::datatypes::Schema;
use marklab_parquet::WriterProperties;

use crate::{
    columnar::{driver::row_link_metadata, logical::arrow_fields},
    multiscale::physical::SpatialPhysicalEncoding,
    CellEmbeddingRowLink, CellEmbeddingRowLinkEntry,
};

use super::super::profile::profile_properties;

pub(in crate::columnar::parquet) const ROOT_NAME: &str = "marklab_cell_embedding_row_link";

pub(in crate::columnar::parquet) fn row_link_schema() -> Schema {
    Schema::new(arrow_fields::<CellEmbeddingRowLinkEntry>())
}

pub(in crate::columnar::parquet) fn writer_properties(
    row_link: &CellEmbeddingRowLink,
) -> WriterProperties {
    let metadata = row_link_metadata(row_link, SpatialPhysicalEncoding::Parquet);
    profile_properties(ROOT_NAME, metadata)
}
