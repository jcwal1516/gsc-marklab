use std::collections::HashMap;

use arrow::datatypes::Schema;
use arrow_ipc::{Precision, Type};

use super::super::super::{
    columns::{schema_fields, validate_schema_features, validate_schema_metadata},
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
    let expected_dimension =
        i32::try_from(table.dimension()).map_err(|_| ColumnarError::SizeOverflow)?;
    let embedding = fields.get(1);
    if embedding.name() != Some("embedding")
        || embedding.nullable()
        || embedding.dictionary().is_some()
        || embedding
            .custom_metadata()
            .is_some_and(|metadata| !metadata.is_empty())
        || embedding.type_type() != Type::FixedSizeList
        || embedding
            .type_as_fixed_size_list()
            .is_none_or(|list| list.listSize() != expected_dimension)
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    let children = embedding
        .children()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidSchema))?;
    if children.len() != 1 {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    let item = children.get(0);
    if item.name() != Some("item")
        || item.nullable()
        || item.dictionary().is_some()
        || item
            .custom_metadata()
            .is_some_and(|metadata| !metadata.is_empty())
        || item.children().is_some_and(|children| !children.is_empty())
        || item.type_type() != Type::FloatingPoint
        || item
            .type_as_floating_point()
            .is_none_or(|floating| floating.precision() != Precision::SINGLE)
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    validate_required_utf8_field(fields.get(2), "embedding_status")
}

pub(super) fn id_column(profile: MatrixPhysicalProfile) -> &'static str {
    profile.id_column()
}

pub(super) fn entity_kind(profile: MatrixPhysicalProfile) -> EmbeddingEntityKind {
    profile.entity_kind()
}
