use std::io::{Cursor, Read, Seek};

use marklab_project::ContentDigest;
use parquet::file::metadata::ParquetMetaData;

use crate::PatchRegionLink;

pub(super) use super::super::super::physical::parquet_failure;
use super::profile::ROOT;
use crate::columnar::{
    logical::aggregate_decoded_bytes,
    multiscale::{
        enforce_decoded_budget, enforce_file_budget, patch_region_metadata,
        validate_patch_region_domain,
    },
    parquet::{
        columns::{prepare_profile, FooterLimits},
        profile::ROW_GROUP_ROWS,
    },
    ColumnarError, EmbeddingColumnarBudgets,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

/// Validated structural declaration for one canonical Parquet patch-region link.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PatchRegionParquetPreflight {
    row_count: u64,
    row_group_count: u32,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
}

impl PatchRegionParquetPreflight {
    pub(super) fn from_prepared(prepared: &PreparedPatchRegionParquet) -> Self {
        Self {
            row_count: prepared.row_count,
            row_group_count: prepared.row_group_count,
            encoded_byte_len: prepared.encoded_byte_len,
            content_digest: prepared.content_digest,
            retained_preflight_bytes: prepared.retained_preflight_bytes,
        }
    }

    /// Exact canonical nonzero-relation row count.
    pub fn row_count(self) -> u64 {
        self.row_count
    }

    /// Number of canonical row groups.
    pub fn row_group_count(self) -> u32 {
        self.row_group_count
    }

    /// Exact encoded Parquet file length.
    pub fn encoded_byte_len(self) -> u64 {
        self.encoded_byte_len
    }

    /// SHA-256 of the exact preflighted bytes.
    pub fn content_digest(self) -> ContentDigest {
        self.content_digest
    }
}

pub(super) struct PreparedPatchRegionParquet {
    pub(super) row_count: u64,
    pub(super) row_group_count: u32,
    pub(super) encoded_byte_len: u64,
    pub(super) content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
    pub(super) metadata: ParquetMetaData,
}

/// Raw-preflight borrowed canonical Parquet patch-region-link bytes.
pub fn preflight_patch_region_link_parquet_bytes(
    bytes: &[u8],
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionParquetPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    let prepared = prepare_reader(
        &mut Cursor::new(bytes),
        encoded,
        ContentDigest::from_bytes(bytes),
        link,
        budgets,
    )?;
    Ok(PatchRegionParquetPreflight::from_prepared(&prepared))
}

pub(super) fn prepare_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PreparedPatchRegionParquet, ColumnarError> {
    enforce_file_budget(encoded_byte_len, budgets)?;
    validate_patch_region_domain(link)?;
    let canonical = link.nonzero_relations();
    enforce_decoded_budget(aggregate_decoded_bytes(canonical, ROW_GROUP_ROWS)?, budgets)?;
    let prepared = prepare_profile(
        reader,
        encoded_byte_len,
        canonical,
        ROOT,
        &patch_region_metadata(SpatialPhysicalEncoding::Parquet, link),
        FooterLimits::PerColumn,
        budgets,
    )?;
    Ok(PreparedPatchRegionParquet {
        row_count: u64::try_from(canonical.len()).map_err(|_| ColumnarError::SizeOverflow)?,
        row_group_count: u32::try_from(prepared.row_group_count)
            .map_err(|_| ColumnarError::SizeOverflow)?,
        encoded_byte_len,
        content_digest,
        retained_preflight_bytes: prepared.retained_preflight_bytes,
        metadata: prepared.metadata,
    })
}
