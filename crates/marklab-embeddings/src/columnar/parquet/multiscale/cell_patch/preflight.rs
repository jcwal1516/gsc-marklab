use std::io::{Cursor, Read, Seek};

use marklab_parquet::ParquetMetaData;
use marklab_project::ContentDigest;

use crate::columnar::parquet::{
    columns::{prepare_profile, FooterLimits},
    multiscale::preflight::preflight_summary,
    profile::ROW_GROUP_ROWS,
};
use crate::CellPatchLink;

pub(super) use super::super::super::physical::parquet_failure;
use super::profile::{ASSIGNMENT_ROOT, EDGE_ROOT};
use crate::columnar::{
    multiscale::{
        cell_patch_metadata, enforce_decoded_budget, enforce_file_budget,
        validate_cell_patch_domain, CellPatchTable,
    },
    ColumnarError, EmbeddingColumnarBudgets,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

preflight_summary!(
    CellPatchAssignmentParquetPreflight,
    "Validated structural declaration for one canonical cell-patch Parquet table."
);
preflight_summary!(
    CellPatchEdgeParquetPreflight,
    "Validated structural declaration for one canonical cell-patch Parquet table."
);

pub(super) struct CommonParquetPreflight {
    pub(super) row_count: u64,
    pub(super) row_group_count: u32,
    pub(super) encoded_byte_len: u64,
    pub(super) content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
    pub(super) metadata: ParquetMetaData,
}

pub fn preflight_cell_patch_assignment_table_parquet_bytes(
    bytes: &[u8],
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentParquetPreflight, ColumnarError> {
    preflight_bytes(bytes, CellPatchTable::Assignment, link, budgets)
        .map(|common| CellPatchAssignmentParquetPreflight::from_common(&common))
}

pub fn preflight_cell_patch_edge_table_parquet_bytes(
    bytes: &[u8],
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeParquetPreflight, ColumnarError> {
    preflight_bytes(bytes, CellPatchTable::Edge, link, budgets)
        .map(|common| CellPatchEdgeParquetPreflight::from_common(&common))
}

fn preflight_bytes(
    bytes: &[u8],
    profile: CellPatchTable,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonParquetPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    prepare_reader(
        &mut Cursor::new(bytes),
        encoded,
        ContentDigest::from_bytes(bytes),
        profile,
        link,
        budgets,
    )
}

pub(super) fn prepare_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    profile: CellPatchTable,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonParquetPreflight, ColumnarError> {
    enforce_file_budget(encoded_byte_len, budgets)?;
    validate_cell_patch_domain(link)?;
    let row_count = profile.row_count(link);
    enforce_decoded_budget(profile.decoded_bytes(link, ROW_GROUP_ROWS)?, budgets)?;
    let metadata = cell_patch_metadata(profile.role(), SpatialPhysicalEncoding::Parquet, link);
    let prepared = match profile {
        CellPatchTable::Assignment => prepare_profile(
            reader,
            encoded_byte_len,
            link.assignments(),
            ASSIGNMENT_ROOT,
            &metadata,
            FooterLimits::PerColumn,
            budgets,
        )?,
        CellPatchTable::Edge => prepare_profile(
            reader,
            encoded_byte_len,
            link.edges(),
            EDGE_ROOT,
            &metadata,
            FooterLimits::PerColumn,
            budgets,
        )?,
    };
    Ok(CommonParquetPreflight {
        row_count: u64::try_from(row_count).map_err(|_| ColumnarError::SizeOverflow)?,
        row_group_count: u32::try_from(prepared.row_group_count)
            .map_err(|_| ColumnarError::SizeOverflow)?,
        encoded_byte_len,
        content_digest,
        retained_preflight_bytes: prepared.retained_preflight_bytes,
        metadata: prepared.metadata,
    })
}
