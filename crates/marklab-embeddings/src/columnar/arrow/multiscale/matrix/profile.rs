use std::collections::HashMap;

use arrow::datatypes::Schema;

use super::super::super::{
    columns::{
        schema_fields, validate_embedding_field, validate_schema_features, validate_schema_metadata,
    },
    physical::validate_required_utf8_field,
};

use crate::{
    columnar::{
        multiscale::{matrix_metadata, MatrixPhysicalProfile, MultiscaleMatrixTable},
        ArrowIpcFailure, ColumnarError,
    },
    EmbeddingEntityKind,
};

pub(super) const COLUMN_COUNT: usize = 3;
pub(super) const NODE_COUNT: usize = 4;
pub(super) const BUFFER_COUNT: usize = 9;

pub(super) fn arrow_failure(reason: ArrowIpcFailure) -> ColumnarError {
    ColumnarError::Arrow { reason }
}

pub(super) fn schema(table: &dyn MultiscaleMatrixTable) -> Result<Schema, ColumnarError> {
    let fields = crate::columnar::multiscale::matrix_schema_fields(
        table.profile(),
        table.dimension(),
        crate::multiscale::physical::SpatialPhysicalEncoding::Arrow,
    )?;
    let metadata = matrix_metadata(
        crate::multiscale::physical::SpatialPhysicalEncoding::Arrow,
        table,
    )?
    .into_iter()
    .collect::<HashMap<_, _>>();
    Ok(Schema::new_with_metadata(fields, metadata))
}

pub(super) fn validate_flatbuffer_schema(
    observed: arrow_ipc::Schema<'_>,
    table: &dyn MultiscaleMatrixTable,
) -> Result<(), ColumnarError> {
    validate_schema_features(observed)?;
    // The caller has validated the table's domain, so its metadata is always available.
    validate_schema_metadata(
        observed,
        &matrix_metadata(
            crate::multiscale::physical::SpatialPhysicalEncoding::Arrow,
            table,
        )?,
    )?;
    let fields = schema_fields(observed, COLUMN_COUNT)?;
    validate_required_utf8_field(fields.get(0), id_column(table.profile()))?;
    validate_embedding_field(fields.get(1), Some(table.dimension()))?;
    validate_required_utf8_field(fields.get(2), "embedding_status")
}

pub(super) fn id_column(profile: MatrixPhysicalProfile) -> &'static str {
    profile.id_column()
}

pub(super) fn entity_kind(profile: MatrixPhysicalProfile) -> EmbeddingEntityKind {
    profile.entity_kind()
}
