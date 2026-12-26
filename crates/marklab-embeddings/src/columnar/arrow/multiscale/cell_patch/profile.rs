use arrow::datatypes::Schema;

use super::super::super::columns::{validate_fields, validate_schema_metadata};
use crate::{
    columnar::{
        logical::arrow_fields,
        multiscale::{cell_patch_metadata, validate_cell_patch_domain, CellPatchTable},
        ArrowIpcFailure, ColumnarError,
    },
    multiscale::physical::SpatialPhysicalEncoding,
    CellPatchAssignment, CellPatchEdge, CellPatchLink,
};

pub(super) fn assignment_schema(link: &CellPatchLink) -> Result<Schema, ColumnarError> {
    validate_cell_patch_domain(link)?;
    Ok(Schema::new_with_metadata(
        arrow_fields::<CellPatchAssignment>(),
        metadata(CellPatchTable::Assignment, link),
    ))
}

pub(super) fn edge_schema(link: &CellPatchLink) -> Result<Schema, ColumnarError> {
    validate_cell_patch_domain(link)?;
    Ok(Schema::new_with_metadata(
        arrow_fields::<CellPatchEdge>(),
        metadata(CellPatchTable::Edge, link),
    ))
}

pub(super) fn expected_schema(
    profile: CellPatchTable,
    link: &CellPatchLink,
) -> Result<Schema, ColumnarError> {
    match profile {
        CellPatchTable::Assignment => assignment_schema(link),
        CellPatchTable::Edge => edge_schema(link),
    }
}

pub(super) fn validate_flatbuffer_schema(
    schema: arrow_ipc::Schema<'_>,
    profile: CellPatchTable,
    link: &CellPatchLink,
) -> Result<(), ColumnarError> {
    match profile {
        CellPatchTable::Assignment => validate_fields::<CellPatchAssignment>(schema)?,
        CellPatchTable::Edge => validate_fields::<CellPatchEdge>(schema)?,
    }
    validate_schema_metadata(schema, &metadata(profile, link))?;
    validate_cell_patch_domain(link)
}

fn metadata(profile: CellPatchTable, link: &CellPatchLink) -> [(String, String); 11] {
    cell_patch_metadata(profile.role(), SpatialPhysicalEncoding::Arrow, link)
}

pub(super) fn arrow_failure(reason: ArrowIpcFailure) -> ColumnarError {
    ColumnarError::Arrow { reason }
}
