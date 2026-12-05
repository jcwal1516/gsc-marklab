use arrow::datatypes::Schema;

use super::super::super::{
    columns::{schema_fields, validate_fields, validate_schema_metadata},
    physical::{validate_required_utf8_field, validate_u64_field},
};
use crate::{
    columnar::{
        logical::arrow_fields,
        multiscale::{cell_patch_metadata, validate_cell_patch_domain},
        ArrowIpcFailure, ColumnarError,
    },
    multiscale::physical::{SpatialArtifactRole, SpatialPhysicalEncoding},
    CellPatchAssignment, CellPatchLink,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CellPatchArrowProfile {
    Assignment,
    Edge,
}

impl CellPatchArrowProfile {
    pub(super) fn role(self) -> SpatialArtifactRole {
        match self {
            Self::Assignment => SpatialArtifactRole::CellPatchAssignment,
            Self::Edge => SpatialArtifactRole::CellPatchEdge,
        }
    }

    pub(super) fn row_count(self, link: &CellPatchLink) -> usize {
        match self {
            Self::Assignment => link.assignment_count(),
            Self::Edge => link.edge_count(),
        }
    }
}

/// Fields of the edge table; its two weight columns are nullable.
pub(super) const EDGE_FIELDS: usize = 4;
/// Body buffers of one edge record batch.
pub(super) const EDGE_BUFFERS: usize = 9;

pub(super) fn assignment_schema(link: &CellPatchLink) -> Result<Schema, ColumnarError> {
    validate_cell_patch_domain(link)?;
    Ok(Schema::new_with_metadata(
        arrow_fields::<CellPatchAssignment>(),
        metadata(CellPatchArrowProfile::Assignment, link),
    ))
}

pub(super) fn edge_schema(link: &CellPatchLink) -> Result<Schema, ColumnarError> {
    validate_cell_patch_domain(link)?;
    Ok(Schema::new_with_metadata(
        crate::columnar::multiscale::cell_patch_edge_fields(),
        metadata(CellPatchArrowProfile::Edge, link),
    ))
}

pub(super) fn expected_schema(
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
) -> Result<Schema, ColumnarError> {
    match profile {
        CellPatchArrowProfile::Assignment => assignment_schema(link),
        CellPatchArrowProfile::Edge => edge_schema(link),
    }
}

pub(super) fn validate_flatbuffer_schema(
    schema: arrow_ipc::Schema<'_>,
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
) -> Result<(), ColumnarError> {
    match profile {
        CellPatchArrowProfile::Assignment => validate_fields::<CellPatchAssignment>(schema)?,
        CellPatchArrowProfile::Edge => validate_edge_fields(schema)?,
    }
    validate_schema_metadata(schema, &metadata(profile, link))?;
    validate_cell_patch_domain(link)
}

fn validate_edge_fields(schema: arrow_ipc::Schema<'_>) -> Result<(), ColumnarError> {
    let fields = schema_fields(schema, EDGE_FIELDS)?;
    validate_u64_field(fields.get(0), "assignment_row", false)?;
    validate_required_utf8_field(fields.get(1), "patch_id")?;
    validate_u64_field(fields.get(2), "weight_numerator", true)?;
    validate_u64_field(fields.get(3), "weight_denominator", true)
}

fn metadata(profile: CellPatchArrowProfile, link: &CellPatchLink) -> [(String, String); 11] {
    cell_patch_metadata(profile.role(), SpatialPhysicalEncoding::Arrow, link)
}

pub(super) fn arrow_failure(reason: ArrowIpcFailure) -> ColumnarError {
    ColumnarError::Arrow { reason }
}
