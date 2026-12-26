use std::{
    io::{Read, Seek},
    str::FromStr,
};

use marklab_project::ContentDigest;

use crate::columnar::parquet::format::{
    ColumnChunk, ColumnMetaData, ColumnOrder, Encoding, FileMetaData, KeyValue, PageEncodingStats,
    RowGroup, SchemaElement,
};

use crate::{
    columnar::{
        CellEmbeddingTablePhysicalBindings, ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
    },
    ExpectedCellSet,
};

use super::super::{
    columns::read_column_chunk,
    compact::CompactLimits,
    physical::{decode_metadata, read_footer, RawFooter},
    profile::{
        MAXIMUM_APPLICATION_METADATA_BYTES, MAXIMUM_DIMENSION, MAXIMUM_FOOTER_BYTES,
        MAXIMUM_PAGE_HEADER_BYTES, MAXIMUM_ROWS, METADATA_KEYS, ROW_GROUP_ROWS,
    },
};
use super::{
    file_metadata::validate_file_metadata, pages::validate_pages, parquet_failure,
    CellEmbeddingParquetPreflight, PreparedCellEmbeddingParquet,
};

pub(in crate::columnar::parquet) fn preflight_cell_embedding_table_parquet_reader<
    R: Read + Seek + ?Sized,
>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    expected: &ExpectedCellSet,
    dimension: u32,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingParquetPreflight, ColumnarError> {
    prepare_cell_embedding_table_parquet_reader(
        reader,
        encoded_byte_len,
        content_digest,
        expected,
        dimension,
        bindings,
        budgets,
    )
    .map(|prepared| prepared.summary)
}

pub(in crate::columnar::parquet) fn prepare_cell_embedding_table_parquet_reader<
    R: Read + Seek + ?Sized,
>(
    reader: &mut R,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    expected: &ExpectedCellSet,
    dimension: u32,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PreparedCellEmbeddingParquet, ColumnarError> {
    if encoded_byte_len > budgets.maximum_file_bytes() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed: encoded_byte_len,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    if dimension == 0 || dimension > MAXIMUM_DIMENSION || expected.cells().len() > MAXIMUM_ROWS {
        return Err(parquet_failure(ParquetFailure::InvalidSchema));
    }
    let RawFooter {
        raw,
        footer_start,
        raw_retained,
    } = read_footer(
        reader,
        encoded_byte_len,
        || footer_compact_limits(expected.cells().len()),
        budgets,
    )?;
    let mut retained = raw_retained;
    validate_file_metadata(
        &raw,
        footer_start,
        expected,
        dimension,
        bindings,
        budgets,
        |start, end, column_index, rows, dimension| {
            let chunk =
                read_column_chunk(reader, start, end, raw_retained, &mut retained, budgets)?;
            validate_pages(&chunk, start, start, end, column_index, rows, dimension)
        },
    )?;
    let row_group_count = raw.row_groups.len();
    let metadata = decode_metadata(raw)?;
    Ok(PreparedCellEmbeddingParquet {
        summary: CellEmbeddingParquetPreflight {
            row_count: u64::try_from(expected.cells().len())
                .map_err(|_| ColumnarError::SizeOverflow)?,
            dimension,
            row_group_count: u32::try_from(row_group_count)
                .map_err(|_| ColumnarError::SizeOverflow)?,
            encoded_byte_len,
            content_digest,
            retained_preflight_bytes: retained,
        },
        metadata,
    })
}

pub(in crate::columnar::parquet) fn declared_table_logical_digest_parquet_reader<
    R: Read + Seek + ?Sized,
>(
    reader: &mut R,
    encoded_byte_len: u64,
    expected: &ExpectedCellSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ContentDigest, ColumnarError> {
    if encoded_byte_len > budgets.maximum_file_bytes() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed: encoded_byte_len,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    let RawFooter { raw, .. } = read_footer(
        reader,
        encoded_byte_len,
        || footer_compact_limits(expected.cells().len()),
        budgets,
    )?;
    let entries = raw
        .key_value_metadata
        .as_ref()
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidMetadata))?;
    if entries.len() != METADATA_KEYS.len()
        || entries
            .iter()
            .zip(METADATA_KEYS)
            .any(|(entry, key)| entry.key != key || entry.value.is_none())
    {
        return Err(parquet_failure(ParquetFailure::InvalidMetadata));
    }
    let declared = entries[2]
        .value
        .as_deref()
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidMetadata))?;
    ContentDigest::from_str(declared).map_err(|_| parquet_failure(ParquetFailure::InvalidMetadata))
}

fn footer_compact_limits(expected_rows: usize) -> Result<CompactLimits, ColumnarError> {
    footer_compact_limits_with_metadata(expected_rows.div_ceil(ROW_GROUP_ROWS), METADATA_KEYS.len())
}

pub(in crate::columnar::parquet) fn footer_compact_limits_with_metadata(
    expected_row_groups: usize,
    metadata_entries: usize,
) -> Result<CompactLimits, ColumnarError> {
    let maximum_collection_elements = expected_row_groups.max(metadata_entries).max(6);
    let maximum_total_elements = expected_row_groups
        .checked_mul(18)
        .and_then(|value| value.checked_add(16))
        .ok_or(ColumnarError::SizeOverflow)?;
    let maximum_fields = expected_row_groups
        .checked_mul(256)
        .and_then(|value| value.checked_add(256))
        .ok_or(ColumnarError::SizeOverflow)?;
    Ok(CompactLimits {
        maximum_depth: 16,
        maximum_fields,
        maximum_collection_elements,
        maximum_total_elements,
        maximum_string_bytes: MAXIMUM_APPLICATION_METADATA_BYTES,
        maximum_total_string_bytes: MAXIMUM_FOOTER_BYTES,
    })
}

pub(in crate::columnar::parquet) fn estimate_raw_preflight_bytes(
    footer_length: usize,
    limits: CompactLimits,
) -> Result<usize, ColumnarError> {
    let maximum_inline_element = [
        size_of::<SchemaElement>(),
        size_of::<RowGroup>(),
        size_of::<ColumnChunk>(),
        size_of::<ColumnMetaData>(),
        size_of::<KeyValue>(),
        size_of::<PageEncodingStats>(),
        size_of::<ColumnOrder>(),
        size_of::<Encoding>(),
        size_of::<String>(),
    ]
    .into_iter()
    .max()
    .ok_or(ColumnarError::SizeOverflow)?;
    let metadata_tree = limits
        .maximum_total_elements
        .checked_mul(maximum_inline_element)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(footer_length))
        .and_then(|value| value.checked_add(size_of::<FileMetaData>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let protocol_state = limits
        .maximum_depth
        .checked_mul(64)
        .ok_or(ColumnarError::SizeOverflow)?;
    let footer_replay = footer_length;
    let page_workspace = MAXIMUM_PAGE_HEADER_BYTES
        .checked_mul(2)
        .and_then(|value| value.checked_add(64 * maximum_inline_element))
        .and_then(|value| value.checked_add(protocol_state))
        .ok_or(ColumnarError::SizeOverflow)?;
    metadata_tree
        .checked_add(protocol_state)
        .and_then(|value| value.checked_add(footer_replay))
        .and_then(|value| value.checked_add(page_workspace))
        .ok_or(ColumnarError::SizeOverflow)
}
