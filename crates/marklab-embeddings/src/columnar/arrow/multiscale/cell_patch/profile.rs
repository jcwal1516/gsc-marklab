use arrow::datatypes::Schema;

use super::super::super::columns::{validate_fields, validate_schema_metadata};
use crate::{
    columnar::{
        logical::arrow_fields,
        multiscale::{cell_patch_metadata, validate_cell_patch_domain},
        ArrowIpcFailure, ColumnarError,
    },
    multiscale::physical::{SpatialArtifactRole, SpatialPhysicalEncoding},
    CellPatchAssignment, CellPatchEdge, CellPatchLink,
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
        arrow_fields::<CellPatchEdge>(),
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
        CellPatchArrowProfile::Edge => validate_fields::<CellPatchEdge>(schema)?,
    }
    validate_schema_metadata(schema, &metadata(profile, link))?;
    validate_cell_patch_domain(link)
}

fn metadata(profile: CellPatchArrowProfile, link: &CellPatchLink) -> [(String, String); 11] {
    cell_patch_metadata(profile.role(), SpatialPhysicalEncoding::Arrow, link)
}

pub(super) fn arrow_failure(reason: ArrowIpcFailure) -> ColumnarError {
    ColumnarError::Arrow { reason }
}
