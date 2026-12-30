use crate::columnar::parquet::format::{
    ColumnMetaData, CompressionCodec, Encoding, FileMetaData, PageType, Type,
};
use crate::columnar::parquet::schema::has_writer_column_orders;

use crate::{
    columnar::{
        embedding_decoded_bytes, enforce_decoded_budget, enforce_row_group_budget,
        CellEmbeddingTablePhysicalBindings, ColumnarError, EmbeddingColumnarBudgets,
        ParquetFailure,
    },
    ExpectedCellSet,
};

use super::super::{
    columns::{validate_application_metadata, validate_row_counts},
    profile::{metadata_entries, CREATED_BY, PARQUET_MAGIC, PUBLIC_BATCH_ROWS, ROW_GROUP_ROWS},
};
use super::{pages::ValidatedPages, parquet_failure, schema::validate_schema};

pub(super) fn validate_file_metadata(
    metadata: &FileMetaData,
    footer_start: usize,
    expected: &ExpectedCellSet,
    dimension: u32,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
    mut page_validator: impl FnMut(usize, usize, usize, usize) -> Result<ValidatedPages, ColumnarError>,
) -> Result<(), ColumnarError> {
    let expected_rows = expected.cells().len();
    validate_row_counts(metadata, expected_rows)?;
    validate_schema(&metadata.schema)?;
    validate_application_metadata(metadata, &metadata_entries(bindings))?;
    let mut string_bytes = [0_usize; 3];
    validate_cell_row_groups(
        metadata,
        footer_start,
        expected_rows,
        budgets,
        |column_index, rows, column| {
            let (expected_type, expected_path, values_per_row): (_, &[&str], _) = match column_index
            {
                0 => (Type::BYTE_ARRAY, &["cell_id"], 1),
                1 => (
                    Type::FLOAT,
                    &["embedding", "list", "element"],
                    usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?,
                ),
                _ => (Type::BYTE_ARRAY, &["embedding_status"], 1),
            };
            let values = rows
                .checked_mul(values_per_row)
                .ok_or(ColumnarError::SizeOverflow)?;
            Ok(column.type_ == expected_type
                && column.path_in_schema == expected_path
                && usize::try_from(column.num_values).ok() == Some(values))
        },
        |start, end, column_index, _, rows| {
            let pages = page_validator(start, end, column_index, rows)?;
            string_bytes[column_index] = string_bytes[column_index]
                .checked_add(pages.string_payload_bytes)
                .ok_or(ColumnarError::SizeOverflow)?;
            Ok(pages.page_count)
        },
    )?;
    let [identifier_bytes, _, status_bytes] = string_bytes;
    enforce_decoded_budget(
        embedding_decoded_bytes(
            expected_rows,
            dimension,
            identifier_bytes,
            status_bytes,
            PUBLIC_BATCH_ROWS,
        )?,
        budgets,
    )
}

/// Walks the three-column row groups of the cell table and the row link, reading each chunk's pages
/// before the next chunk. `matches_column` gets column index, rows and metadata. `validate_pages`
/// gets chunk start and end, column index, first row and rows, and returns the page count.
pub(in crate::columnar::parquet) fn validate_cell_row_groups(
    metadata: &FileMetaData,
    footer_start: usize,
    expected_rows: usize,
    budgets: EmbeddingColumnarBudgets,
    matches_column: impl Fn(usize, usize, &ColumnMetaData) -> Result<bool, ColumnarError>,
    mut validate_pages: impl FnMut(usize, usize, usize, usize, usize) -> Result<usize, ColumnarError>,
) -> Result<(), ColumnarError> {
    if metadata.created_by.as_deref() != Some(CREATED_BY)
        || metadata.encryption_algorithm.is_some()
        || metadata.footer_signing_key_metadata.is_some()
        || metadata.column_orders.as_ref().is_none_or(|orders| {
            orders.len() != 3 || !has_writer_column_orders(&metadata.schema, orders)
        })
    {
        return Err(parquet_failure(ParquetFailure::InvalidMetadata));
    }
    let mut aggregate_rows = 0_usize;
    let mut next_offset = PARQUET_MAGIC.len();
    for (group_index, group) in metadata.row_groups.iter().enumerate() {
        let rows = expected_rows
            .checked_sub(aggregate_rows)
            .ok_or(ColumnarError::SizeOverflow)?
            .min(ROW_GROUP_ROWS);
        if usize::try_from(group.num_rows).ok() != Some(rows)
            || group.columns.len() != 3
            || group.sorting_columns.is_some()
            || group.ordinal != i16::try_from(group_index).ok()
            || group
                .file_offset
                .and_then(|value| usize::try_from(value).ok())
                != Some(next_offset)
        {
            return Err(parquet_failure(ParquetFailure::InvalidRowGroup));
        }
        let mut group_bytes = 0_usize;
        for (column_index, column) in group.columns.iter().enumerate() {
            if column.file_path.is_some()
                || column.file_offset != 0
                || column.offset_index_offset.is_some()
                || column.offset_index_length.is_some()
                || column.column_index_offset.is_some()
                || column.column_index_length.is_some()
                || column.crypto_metadata.is_some()
                || column.encrypted_column_metadata.is_some()
            {
                return Err(parquet_failure(ParquetFailure::ForbiddenAuxiliaryData));
            }
            let column_metadata = column
                .meta_data
                .as_ref()
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidColumnChunk))?;
            if column_metadata.codec != CompressionCodec::UNCOMPRESSED {
                return Err(parquet_failure(ParquetFailure::UnsupportedCompression));
            }
            if column_metadata.encodings != [Encoding::PLAIN, Encoding::RLE] {
                return Err(parquet_failure(ParquetFailure::UnsupportedEncoding));
            }
            if column_metadata.key_value_metadata.is_some()
                || column_metadata.index_page_offset.is_some()
                || column_metadata.dictionary_page_offset.is_some()
                || column_metadata.statistics.is_some()
                || column_metadata.bloom_filter_offset.is_some()
                || column_metadata.bloom_filter_length.is_some()
                || column_metadata.size_statistics.is_some()
                || column_metadata.geospatial_statistics.is_some()
            {
                return Err(parquet_failure(ParquetFailure::ForbiddenAuxiliaryData));
            }
            if !matches_column(column_index, rows, column_metadata)?
                || column_metadata.total_compressed_size <= 0
                || column_metadata.total_compressed_size != column_metadata.total_uncompressed_size
                || column_metadata
                    .encoding_stats
                    .as_ref()
                    .is_none_or(|statistics| {
                        statistics.len() != 1
                            || statistics[0].page_type != PageType::DATA_PAGE_V2
                            || statistics[0].encoding != Encoding::PLAIN
                            || statistics[0].count <= 0
                    })
            {
                return Err(parquet_failure(ParquetFailure::InvalidColumnChunk));
            }
            let start = usize::try_from(column_metadata.data_page_offset)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidColumnChunk))?;
            let length = usize::try_from(column_metadata.total_compressed_size)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidColumnChunk))?;
            if start != next_offset {
                return Err(parquet_failure(ParquetFailure::InvalidColumnChunk));
            }
            next_offset = start
                .checked_add(length)
                .ok_or(ColumnarError::SizeOverflow)?;
            if next_offset > footer_start {
                return Err(parquet_failure(ParquetFailure::InvalidColumnChunk));
            }
            let pages = validate_pages(start, next_offset, column_index, aggregate_rows, rows)?;
            if column_metadata
                .encoding_stats
                .as_ref()
                .is_none_or(|statistics| i32::try_from(pages).ok() != Some(statistics[0].count))
            {
                return Err(parquet_failure(ParquetFailure::InvalidPage));
            }
            group_bytes = group_bytes
                .checked_add(length)
                .ok_or(ColumnarError::SizeOverflow)?;
        }
        if usize::try_from(group.total_byte_size).ok() != Some(group_bytes)
            || group
                .total_compressed_size
                .and_then(|value| usize::try_from(value).ok())
                != Some(group_bytes)
        {
            return Err(parquet_failure(ParquetFailure::InvalidRowGroup));
        }
        enforce_row_group_budget(group_bytes, budgets)?;
        aggregate_rows = aggregate_rows
            .checked_add(rows)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    if aggregate_rows != expected_rows || next_offset != footer_start {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    Ok(())
}
