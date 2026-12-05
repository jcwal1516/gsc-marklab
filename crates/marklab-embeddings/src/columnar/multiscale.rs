use marklab_project::{ArtifactId, ArtifactRecord, ContentDigest};

use crate::multiscale::physical::{
    encoding_version, record_matches_encoding, schema_id, SpatialArtifactRole,
    SpatialPhysicalEncoding,
};
use crate::{PatchFootprint, PatchOverlapEdge};

use super::logical::{ColumnRole, LogicalColumn, LogicalRow};

mod cell_patch;
pub(crate) mod matrix;
mod patch_region;

pub(crate) use crate::multiscale::physical::MatrixPhysicalProfile;
pub(crate) use cell_patch::{
    assignment_decoded_bytes, cell_patch_assignment_fields, cell_patch_dependencies,
    cell_patch_edge_fields, cell_patch_metadata, edge_decoded_bytes, validate_cell_patch_domain,
    CELL_PATCH_METADATA_KEYS,
};
pub(crate) use matrix::{
    matrix_decoded_bytes, matrix_dependencies, matrix_metadata, matrix_schema_fields,
    validate_matrix_domain, MatrixPhysicalAccumulator, MultiscaleMatrixTable, MATRIX_METADATA_KEYS,
};
pub(crate) use patch_region::{
    patch_region_dependencies, patch_region_metadata, validate_patch_region_domain,
    PATCH_REGION_METADATA_KEYS,
};

/// Require a spatial artifact record to declare exactly this encoding, row count, encoded
/// length and dependency set.
pub(crate) fn validate_spatial_record(
    record: &ArtifactRecord,
    encoded_len: u64,
    role: SpatialArtifactRole,
    encoding: SpatialPhysicalEncoding,
    row_count: usize,
    dependencies: &[ArtifactId],
) -> Result<(), ColumnarError> {
    let row_count = u64::try_from(row_count).map_err(|_| ColumnarError::SizeOverflow)?;
    if !record_matches_encoding(record, role, encoding, row_count)
        || record.content().byte_len() != encoded_len
        || record.dependencies() != dependencies
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

pub(crate) fn footprint_dependencies(footprints: &crate::PatchFootprintSet) -> Vec<ArtifactId> {
    let mut dependencies = vec![
        footprints.expected_patches_artifact_id(),
        footprints.patch_context_artifact_id(),
    ];
    dependencies.sort_unstable();
    dependencies
}

pub(crate) fn overlap_dependencies(
    footprints: &crate::PatchFootprintSet,
    overlap: &crate::PatchOverlapGraph,
) -> Vec<ArtifactId> {
    let mut dependencies = vec![
        overlap.expected_patches_artifact_id(),
        footprints.patch_context_artifact_id(),
        overlap.patch_footprints_artifact_id(),
    ];
    dependencies.sort_unstable();
    dependencies
}

/// Exact encoded identity emitted by one canonical spatial-table writer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpatialColumnarWriteSummary {
    content_digest: ContentDigest,
    encoded_byte_len: u64,
    row_count: u64,
}

impl SpatialColumnarWriteSummary {
    pub(crate) fn new(
        content_digest: ContentDigest,
        encoded_byte_len: u64,
        row_count: u64,
    ) -> Self {
        Self {
            content_digest,
            encoded_byte_len,
            row_count,
        }
    }

    /// SHA-256 of the exact encoded bytes.
    pub fn content_digest(self) -> ContentDigest {
        self.content_digest
    }

    /// Exact encoded byte length.
    pub fn encoded_byte_len(self) -> u64 {
        self.encoded_byte_len
    }

    /// Number of encoded canonical rows.
    pub fn row_count(self) -> u64 {
        self.row_count
    }
}

pub(crate) use super::error::{
    enforce_decoded_budget, enforce_file_budget, enforce_retained_budget, enforce_row_group_budget,
};
pub(crate) use super::{ArrowIpcFailure, ColumnarError};

pub(crate) fn validate_footprint_domain(
    expected: &crate::ExpectedPatchSet,
    context: &crate::PatchEmbeddingContext,
    footprints: &crate::PatchFootprintSet,
) -> Result<(), ColumnarError> {
    if expected.owning_slide_id() != context.owning_slide_id()
        || footprints.expected_patches_artifact_id() == footprints.patch_context_artifact_id()
        || expected.logical_digest() != footprints.expected_patches_logical_digest()
        || context.logical_digest() != footprints.patch_context_logical_digest()
        || expected.ids().len() != footprints.footprints().len()
        || expected
            .ids()
            .iter()
            .zip(footprints.footprints())
            .any(|(expected_id, footprint)| expected_id != footprint.patch_id())
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

pub(crate) fn validate_overlap_domain(
    expected: &crate::ExpectedPatchSet,
    context: &crate::PatchEmbeddingContext,
    footprints: &crate::PatchFootprintSet,
    overlap: &crate::PatchOverlapGraph,
) -> Result<(), ColumnarError> {
    validate_footprint_domain(expected, context, footprints)?;
    if overlap.expected_patches_artifact_id() == overlap.patch_footprints_artifact_id()
        || overlap.patch_footprints_artifact_id() == footprints.patch_context_artifact_id()
        || overlap.expected_patches_artifact_id() != footprints.expected_patches_artifact_id()
        || overlap.expected_patches_logical_digest() != expected.logical_digest()
        || overlap.patch_footprints_logical_digest() != footprints.logical_digest()
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

/// The canonical patch-footprint columns, shared by the Arrow IPC and Parquet profiles.
impl LogicalRow for PatchFootprint {
    const COLUMNS: &'static [LogicalColumn<Self>] = &[
        LogicalColumn::utf8("patch_id", ColumnRole::Key, |row| row.patch_id().as_str()),
        LogicalColumn::int64("origin_x_px", ColumnRole::Value, |row| row.origin_px()[0]),
        LogicalColumn::int64("origin_y_px", ColumnRole::Value, |row| row.origin_px()[1]),
    ];
}

/// The canonical patch-overlap edge columns, shared by the Arrow IPC and Parquet profiles.
impl LogicalRow for PatchOverlapEdge {
    const COLUMNS: &'static [LogicalColumn<Self>] = &[
        LogicalColumn::utf8("left_patch_id", ColumnRole::Key, |row| {
            row.left_patch_id().as_str()
        }),
        LogicalColumn::utf8("right_patch_id", ColumnRole::Key, |row| {
            row.right_patch_id().as_str()
        }),
    ];
}

pub(crate) const FOOTPRINT_METADATA_KEYS: [&str; 7] = [
    "marklab.encoding_version",
    "marklab.expected_patches_artifact_id",
    "marklab.logical_digest",
    "marklab.owning_slide_id",
    "marklab.patch_context_artifact_id",
    "marklab.schema_id",
    "marklab.schema_version",
];

pub(crate) const OVERLAP_METADATA_KEYS: [&str; 8] = [
    "marklab.encoding_version",
    "marklab.expected_patches_artifact_id",
    "marklab.footprint_artifact_id",
    "marklab.logical_digest",
    "marklab.owning_slide_id",
    "marklab.patch_context_artifact_id",
    "marklab.schema_id",
    "marklab.schema_version",
];

/// Application metadata of a footprint table in `encoding`.
pub(crate) fn footprint_metadata(
    encoding: SpatialPhysicalEncoding,
    expected: &crate::ExpectedPatchSet,
    footprints: &crate::PatchFootprintSet,
) -> [(String, String); 7] {
    let role = SpatialArtifactRole::Footprint;
    let values = [
        encoding_version(role, encoding).to_owned(),
        footprints.expected_patches_artifact_id().to_string(),
        footprints.logical_digest().to_string(),
        expected.owning_slide_id().as_str().to_owned(),
        footprints.patch_context_artifact_id().to_string(),
        schema_id(role).to_owned(),
        "1".to_owned(),
    ];
    std::array::from_fn(|index| {
        (
            FOOTPRINT_METADATA_KEYS[index].to_owned(),
            values[index].clone(),
        )
    })
}

/// Application metadata of an overlap table in `encoding`.
pub(crate) fn overlap_metadata(
    encoding: SpatialPhysicalEncoding,
    expected: &crate::ExpectedPatchSet,
    footprints: &crate::PatchFootprintSet,
    overlap: &crate::PatchOverlapGraph,
) -> [(String, String); 8] {
    let role = SpatialArtifactRole::Overlap;
    let values = [
        encoding_version(role, encoding).to_owned(),
        overlap.expected_patches_artifact_id().to_string(),
        overlap.patch_footprints_artifact_id().to_string(),
        overlap.logical_digest().to_string(),
        expected.owning_slide_id().as_str().to_owned(),
        footprints.patch_context_artifact_id().to_string(),
        schema_id(role).to_owned(),
        "1".to_owned(),
    ];
    std::array::from_fn(|index| {
        (
            OVERLAP_METADATA_KEYS[index].to_owned(),
            values[index].clone(),
        )
    })
}
