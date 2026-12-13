use crate::{
    columnar::{
        arrow::columns,
        logical::arrow_fields,
        multiscale::{patch_region_metadata, validate_patch_region_domain},
        ArrowIpcFailure, ColumnarError,
    },
    multiscale::physical::{SpatialArtifactRole, SpatialPhysicalEncoding},
    PatchRegionDeclaration, PatchRegionLink,
};
use arrow::datatypes::Schema;

pub(super) fn schema(link: &PatchRegionLink) -> Result<Schema, ColumnarError> {
    validate_patch_region_domain(link)?;
    Ok(Schema::new_with_metadata(
        arrow_fields::<PatchRegionDeclaration>(),
        metadata(link),
    ))
}

pub(super) fn validate_flatbuffer_schema(
    schema: arrow_ipc::Schema<'_>,
    link: &PatchRegionLink,
) -> Result<(), ColumnarError> {
    columns::validate_schema::<PatchRegionDeclaration>(schema, &metadata(link))?;
    validate_patch_region_domain(link)
}

fn metadata(link: &PatchRegionLink) -> [(String, String); 13] {
    patch_region_metadata(SpatialPhysicalEncoding::Arrow, link)
}

pub(super) fn role() -> SpatialArtifactRole {
    SpatialArtifactRole::PatchRegion
}

pub(super) fn arrow_failure(reason: ArrowIpcFailure) -> ColumnarError {
    ColumnarError::Arrow { reason }
}
