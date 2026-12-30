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
