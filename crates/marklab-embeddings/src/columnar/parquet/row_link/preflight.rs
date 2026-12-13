use std::io::{Cursor, Read, Seek};

#[cfg(test)]
use crate::columnar::parquet::format::{PageHeader, TSerializable};
use marklab_project::ContentDigest;
use parquet::file::metadata::ParquetMetaData;

use crate::columnar::parquet::format::{CompressionCodec, Encoding, FileMetaData, PageType};

use crate::columnar::parquet::schema::has_writer_column_orders;
use crate::{CellEmbeddingRowLink, CellEmbeddingRowLinkEntry, ExpectedCellSet};

use super::super::super::{
    driver::{row_link_metadata, ROW_LINK_METADATA_KEYS},
    enforce_decoded_budget, enforce_file_budget, enforce_row_group_budget, ColumnarError,
    EmbeddingColumnarBudgets, ParquetFailure,
};
#[cfg(test)]
use super::super::{compact::BoundedCompactProtocol, profile::TRAILER_BYTES};
use super::{
    super::{
        columns::{
            column_profile, read_column_chunk, validate_application_metadata, validate_row_counts,
            validate_schema,
        },
        physical::{decode_stock_metadata, read_footer, RawFooter},
        preflight::footer_compact_limits_with_metadata,
        profile::{CREATED_BY, MAXIMUM_ROWS, PARQUET_MAGIC, ROW_GROUP_ROWS},
    },
    profile::ROOT_NAME,
    writer::estimate_decoded_bytes,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

mod file_metadata;
mod footer;
mod levels;
pub(in crate::columnar::parquet) mod pages;

#[cfg(test)]
use crate::columnar::parquet::physical::page_limits;
pub(super) use footer::{
    preflight_cell_embedding_row_link_parquet_reader,
    prepare_cell_embedding_row_link_parquet_reader,
};

/// Validated structural declaration for one canonical row-link Parquet file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CellEmbeddingRowLinkParquetPreflight {
    row_count: u64,
    row_group_count: u32,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
}

pub(super) struct PreparedCellEmbeddingRowLinkParquet {
    pub(super) summary: CellEmbeddingRowLinkParquetPreflight,
    pub(super) metadata: ParquetMetaData,
}

impl CellEmbeddingRowLinkParquetPreflight {
    /// Declared canonical rows.
    pub fn row_count(self) -> u64 {
        self.row_count
    }

    /// Number of canonical Parquet row groups.
    pub fn row_group_count(self) -> u32 {
        self.row_group_count
    }

    /// Exact encoded Parquet byte length.
    pub fn encoded_byte_len(self) -> u64 {
        self.encoded_byte_len
    }

    /// SHA-256 of the exact preflighted bytes.
    pub fn content_digest(self) -> ContentDigest {
        self.content_digest
    }
}

/// Validate hostile borrowed row-link Parquet bytes before stock decoding.
pub fn preflight_cell_embedding_row_link_parquet_bytes(
    bytes: &[u8],
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingRowLinkParquetPreflight, ColumnarError> {
    let encoded_byte_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_byte_len, budgets)?;
    preflight_cell_embedding_row_link_parquet_reader(
        &mut Cursor::new(bytes),
        encoded_byte_len,
        ContentDigest::from_bytes(bytes),
        expected,
        row_link,
        budgets,
    )
}

fn parquet_failure(reason: ParquetFailure) -> ColumnarError {
    ColumnarError::Parquet { reason }
}

#[cfg(test)]
mod tests;
