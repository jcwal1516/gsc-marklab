//! Parquet layout of a logical column profile: schema elements, column chunks, PLAIN pages,
//! raw preflight, stock row-group decode, writer estimates and the row-group writer.

use std::{
    io::{Read, Seek, SeekFrom, Write},
    mem::size_of,
    sync::Arc,
};

use arrow::{array::RecordBatchReader, datatypes::Schema, record_batch::RecordBatch};
use bytes::Bytes;
use parquet::{
    arrow::{
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder},
        arrow_writer::{ArrowWriter, ArrowWriterOptions},
    },
    file::{
        metadata::{ParquetMetaData, RowGroupMetaData},
        properties::WriterProperties,
    },
};

use super::{
    compact::CompactLimits,
    format::{
        ColumnMetaData, Encoding, FieldRepetitionType, FileMetaData, PageHeader, PageType,
        SchemaElement, Type,
    },
    levels::check_level_stream,
    physical::{
        decode_stock_metadata, level_error, parquet_failure, read_data_page, read_exact_at,
        read_footer, validate_fixed_width, validate_plain_strings, validate_plain_u64,
        validate_row_group_tree, validate_strings, validated_stock_group_range, PhysicalDataPage,
        RawFooter,
    },
    preflight::footer_compact_limits_with_metadata,
    profile::{
        MAXIMUM_APPLICATION_METADATA_BYTES, MAXIMUM_FOOTER_BYTES, MAXIMUM_PAGE_BYTES, PAGE_ROWS,
        PUBLIC_BATCH_ROWS, ROW_GROUP_ROWS,
    },
    reader::RowGroupWindow,
    schema::{is_flat_group, is_required_i64, is_required_utf8, is_unsigned_u64},
    writer::{
        estimate_metadata_retained_bytes_for_columns, ParquetDigestingWriter,
        WRITER_FIXED_RETAINED_BYTES,
    },
};
use crate::columnar::{
    arrow::physical::validity_bytes,
    enforce_decoded_budget, enforce_retained_budget, enforce_row_group_budget,
    logical::{
        build_record_batch, decoded_bytes, text_bytes, validate_metadata_entries,
        visit_stock_batch, ColumnValues, LogicalColumn, LogicalRow, StockRow,
    },
    ColumnarError, EmbeddingColumnarBudgets, ParquetFailure, SpatialColumnarWriteSummary,
};

/// Column capacity of the shared row-group validator; the widest flat profile has six columns.
pub(in crate::columnar::parquet) const MAXIMUM_PROFILE_COLUMNS: usize = 6;

fn physical_type<R>(column: &LogicalColumn<R>) -> Type {
    match column.values {
        ColumnValues::Utf8(_) => Type::BYTE_ARRAY,
        ColumnValues::UInt64(_) | ColumnValues::Int64(_) | ColumnValues::OptionalUInt64(_) => {
            Type::INT64
        }
    }
}

/// Require the raw schema to be the profile's flat group of columns under `root`.
pub(in crate::columnar::parquet) fn validate_schema<R: LogicalRow>(
    schema: &[SchemaElement],
    root: &str,
) -> Result<(), ColumnarError> {
    let columns = R::COLUMNS;
    if schema.len() != columns.len() + 1
        || !is_flat_group(&schema[0], root, columns.len() as i32)
        || columns
            .iter()
            .zip(&schema[1..])
            .any(|(column, element)| match column.values {
                ColumnValues::Utf8(_) => !is_required_utf8(element, column.name),
                ColumnValues::UInt64(_) => {
                    !is_unsigned_u64(element, column.name, FieldRepetitionType::REQUIRED)
                }
                ColumnValues::Int64(_) => !is_required_i64(element, column.name),
                ColumnValues::OptionalUInt64(_) => {
                    !is_unsigned_u64(element, column.name, FieldRepetitionType::OPTIONAL)
                }
            })
    {
        return Err(parquet_failure(ParquetFailure::InvalidSchema));
    }
    Ok(())
}

/// Physical type and path of one column chunk.
pub(in crate::columnar::parquet) fn column_profile<R: LogicalRow>(
    index: usize,
) -> Result<(Type, &'static str), ColumnarError> {
    R::COLUMNS
        .get(index)
        .map(|column| (physical_type(column), column.name))
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidRowGroup))
}

/// Compact-Thrift footer limits a kind applies; each kind keeps the limits it has always applied.
#[derive(Clone, Copy)]
pub(in crate::columnar::parquet) enum FooterLimits {
    /// Elements derived from the column and metadata counts (`footer_compact_limits`).
    PerColumn,
    /// Eighteen elements per row group plus sixteen, for at most six columns.
    PerRowGroup,
}

/// Compact-Thrift limits for the footer of a flat profile.
pub(in crate::columnar::parquet) fn footer_compact_limits(
    expected_groups: usize,
    columns: usize,
    metadata_entries: usize,
) -> Result<CompactLimits, ColumnarError> {
    let schema_elements = columns.checked_add(1).ok_or(ColumnarError::SizeOverflow)?;
    let per_group_elements = columns
        .checked_mul(5)
        .and_then(|value| value.checked_add(1))
        .ok_or(ColumnarError::SizeOverflow)?;
    let top_level_elements = columns
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .and_then(|value| value.checked_add(metadata_entries))
        .ok_or(ColumnarError::SizeOverflow)?;
    let maximum_total_elements = expected_groups
        .checked_mul(per_group_elements)
        .and_then(|value| value.checked_add(top_level_elements))
        .ok_or(ColumnarError::SizeOverflow)?;
    let maximum_fields = expected_groups
        .checked_mul(256)
        .and_then(|value| value.checked_add(256))
        .ok_or(ColumnarError::SizeOverflow)?;
    Ok(CompactLimits {
        maximum_depth: 16,
        maximum_fields,
        maximum_collection_elements: expected_groups
            .max(metadata_entries)
            .max(schema_elements)
            .max(columns),
        maximum_total_elements,
        maximum_string_bytes: MAXIMUM_APPLICATION_METADATA_BYTES,
        maximum_total_string_bytes: MAXIMUM_FOOTER_BYTES,
    })
}

/// Row counts, schema, application metadata and row-group tree of a raw footer.
#[allow(clippy::too_many_arguments)]
fn validate_metadata_tree<R: LogicalRow, F>(
    footer_start: usize,
    metadata: &FileMetaData,
    expected_rows: usize,
    root: &str,
    expected_metadata: &[(String, String)],
    budgets: EmbeddingColumnarBudgets,
    page_validator: F,
) -> Result<(), ColumnarError>
where
    F: FnMut(usize, usize, usize, usize, usize) -> Result<usize, ColumnarError>,
{
    validate_row_counts(metadata, expected_rows)?;
    validate_schema::<R>(&metadata.schema, root)?;
    validate_application_metadata(metadata, expected_metadata)?;
    validate_row_group_tree::<MAXIMUM_PROFILE_COLUMNS, _, _>(
        footer_start,
        metadata,
        expected_rows,
        R::COLUMNS.len(),
        budgets,
        |column_index, rows, column_metadata| {
            let (expected_type, expected_path) = column_profile::<R>(column_index)?;
            validate_column_chunk(column_metadata, expected_type, expected_path, rows)
        },
        page_validator,
    )
}

/// Require format version 2, `expected_rows` rows and one row group per `ROW_GROUP_ROWS` rows.
pub(in crate::columnar::parquet) fn validate_row_counts(
    metadata: &FileMetaData,
    expected_rows: usize,
) -> Result<(), ColumnarError> {
    if metadata.version != 2
        || usize::try_from(metadata.num_rows).ok() != Some(expected_rows)
        || metadata.row_groups.len() != expected_rows.div_ceil(ROW_GROUP_ROWS)
    {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    Ok(())
}

/// Require the footer's application metadata to be exactly `expected`.
pub(in crate::columnar::parquet) fn validate_application_metadata(
    metadata: &FileMetaData,
    expected: &[(String, String)],
) -> Result<(), ColumnarError> {
    let failure = parquet_failure(ParquetFailure::InvalidMetadata);
    let entries = metadata.key_value_metadata.as_ref().ok_or(failure)?;
    validate_metadata_entries(
        entries
            .iter()
            .map(|entry| (Some(entry.key.as_str()), entry.value.as_deref())),
        expected,
        MAXIMUM_APPLICATION_METADATA_BYTES,
        failure,
    )
}

/// Require one column chunk's physical type, path and value count.
pub(in crate::columnar::parquet) fn validate_column_chunk(
    column: &ColumnMetaData,
    expected_type: Type,
    expected_path: &str,
    values: usize,
) -> Result<(), ColumnarError> {
    if column.type_ != expected_type
        || column
            .path_in_schema
            .iter()
            .map(String::as_str)
            .ne(std::iter::once(expected_path))
        || usize::try_from(column.num_values).ok() != Some(values)
    {
        return Err(parquet_failure(ParquetFailure::InvalidRowGroup));
    }
    Ok(())
}

/// A raw footer, row-group tree and pages that passed the bounded preflight.
pub(in crate::columnar::parquet) struct PreparedProfile {
    pub(in crate::columnar::parquet) metadata: ParquetMetaData,
    pub(in crate::columnar::parquet) retained_preflight_bytes: usize,
    pub(in crate::columnar::parquet) row_group_count: usize,
}

/// Preflight the footer, row groups and every PLAIN page against the canonical rows, then decode
/// the stock metadata within the preflight's retained bound.
#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn prepare_profile<R: LogicalRow, S: Read + Seek + ?Sized>(
    reader: &mut S,
    encoded_byte_len: u64,
    canonical: &[R],
    root: &str,
    expected_metadata: &[(String, String)],
    footer_limits: FooterLimits,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PreparedProfile, ColumnarError> {
    let row_count = canonical.len();
    let groups = row_count.div_ceil(ROW_GROUP_ROWS);
    let RawFooter {
        footer,
        raw,
        footer_start,
        raw_retained,
        stock_retained,
    } = read_footer(
        reader,
        encoded_byte_len,
        || match footer_limits {
            FooterLimits::PerColumn => {
                footer_compact_limits(groups, R::COLUMNS.len(), expected_metadata.len())
            }
            FooterLimits::PerRowGroup => {
                footer_compact_limits_with_metadata(groups, expected_metadata.len())
            }
        },
        budgets,
    )?;
    let mut retained = raw_retained.max(stock_retained);
    validate_metadata_tree::<R, _>(
        footer_start,
        &raw,
        row_count,
        root,
        expected_metadata,
        budgets,
        |start, end, column, group_start, rows| {
            let chunk =
                read_column_chunk(reader, start, end, raw_retained, &mut retained, budgets)?;
            validate_pages(
                &chunk,
                start,
                start,
                end,
                column,
                group_start,
                rows,
                Some(canonical),
                no_presence,
            )
        },
    )?;
    let row_group_count = raw.row_groups.len();
    drop(raw);
    let metadata = decode_stock_metadata(&footer, row_count, stock_retained)?;
    Ok(PreparedProfile {
        metadata,
        retained_preflight_bytes: retained,
        row_group_count,
    })
}

/// Read one column chunk while the raw footer is held, charging both to the retained budget and
/// raising `retained` to the peak.
pub(in crate::columnar::parquet) fn read_column_chunk<S: Read + Seek + ?Sized>(
    reader: &mut S,
    start: usize,
    end: usize,
    raw_retained: usize,
    retained: &mut usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<Vec<u8>, ColumnarError> {
    let chunk_len = end.checked_sub(start).ok_or(ColumnarError::SizeOverflow)?;
    let peak = raw_retained
        .checked_add(chunk_len)
        .ok_or(ColumnarError::SizeOverflow)?;
    *retained = (*retained).max(peak);
    enforce_retained_budget(peak, budgets)?;
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(chunk_len)
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: chunk_len,
        })?;
    chunk.resize(chunk_len, 0);
    read_exact_at(
        reader,
        u64::try_from(start).map_err(|_| ColumnarError::SizeOverflow)?,
        &mut chunk,
    )?;
    Ok(chunk)
}

/// Validate the Data Page V2 sequence of one column chunk. With `canonical`, every PLAIN value
/// must equal the canonical rows; without it, only the PLAIN encoding is checked, and `presence`
/// says which rows of an optional column hold a value.
#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn validate_pages<R: LogicalRow>(
    bytes: &[u8],
    base_offset: usize,
    start: usize,
    end: usize,
    column_index: usize,
    group_start_row: usize,
    group_rows: usize,
    canonical: Option<&[R]>,
    presence: impl Fn(usize) -> Option<bool>,
) -> Result<usize, ColumnarError> {
    let optional = match R::COLUMNS.get(column_index).map(|column| column.values) {
        Some(ColumnValues::OptionalUInt64(get)) => Some(get),
        _ => None,
    };
    validate_page_sequence(
        bytes,
        base_offset,
        start,
        end,
        group_rows,
        ParquetFailure::InvalidPage,
        |page, page_start_row| {
            let absolute_start = group_start_row
                .checked_add(page_start_row)
                .ok_or(ColumnarError::SizeOverflow)?;
            let Some(get) = optional else {
                let rows = validate_page_declarations(
                    &page.header,
                    page.body.len(),
                    page.body.len(),
                    page.end,
                    end,
                    page_start_row,
                    group_rows,
                )?;
                validate_plain_values(page.body, column_index, absolute_start, rows, canonical)?;
                return Ok(rows);
            };
            let invalid = || parquet_failure(ParquetFailure::InvalidPage);
            let (rows, nulls, definitions) =
                validate_optional_declarations(&page.header, page_start_row, group_rows)?;
            let levels = page.body.get(..definitions).ok_or_else(invalid)?;
            validate_presence(levels, rows, nulls, |row| {
                let row = absolute_start.checked_add(row)?;
                match canonical {
                    Some(canonical) => canonical.get(row).map(|row| get(row).is_some()),
                    None => presence(row),
                }
            })?;
            let data = page.body.get(definitions..).ok_or_else(invalid)?;
            match canonical {
                Some(canonical) => {
                    let end = absolute_start
                        .checked_add(rows)
                        .ok_or(ColumnarError::SizeOverflow)?;
                    let selected = canonical.get(absolute_start..end).ok_or_else(invalid)?;
                    validate_plain_u64(data, selected.iter().filter_map(get))?;
                }
                None => validate_fixed_width(data, rows - nulls, 8)?,
            }
            Ok(rows)
        },
    )
}

/// Presence for kinds without optional columns.
pub(in crate::columnar::parquet) fn no_presence(_row: usize) -> Option<bool> {
    None
}

/// Require one statistics-free PLAIN Data Page V2 of exactly the next rows of an optional column,
/// with definition levels; returns its row count, null count and definition-level bytes.
fn validate_optional_declarations(
    header: &PageHeader,
    page_start_row: usize,
    group_rows: usize,
) -> Result<(usize, usize, usize), ColumnarError> {
    let invalid = || parquet_failure(ParquetFailure::InvalidPage);
    let page = header.data_page_header_v2.as_ref().ok_or_else(invalid)?;
    let rows = usize::try_from(page.num_rows).map_err(|_| invalid())?;
    let values = usize::try_from(page.num_values).map_err(|_| invalid())?;
    let nulls = usize::try_from(page.num_nulls).map_err(|_| invalid())?;
    let definitions = usize::try_from(page.definition_levels_byte_length).map_err(|_| invalid())?;
    let repetitions = usize::try_from(page.repetition_levels_byte_length).map_err(|_| invalid())?;
    if rows == 0
        || rows != group_rows.saturating_sub(page_start_row).min(PAGE_ROWS)
        || values != rows
        || repetitions != 0
        || definitions == 0
        || page_start_row
            .checked_add(rows)
            .is_none_or(|value| value > group_rows)
    {
        return Err(invalid());
    }
    Ok((rows, nulls, definitions))
}

/// Require the null count and definition levels of one page of an optional column to follow
/// `present` for each page row.
pub(in crate::columnar::parquet) fn validate_presence(
    levels: &[u8],
    rows: usize,
    nulls: usize,
    present: impl Fn(usize) -> Option<bool>,
) -> Result<(), ColumnarError> {
    let absent = (0..rows).try_fold(0_usize, |count, row| {
        present(row)
            .map(|present| count + usize::from(!present))
            .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))
    })?;
    if nulls != absent {
        return Err(parquet_failure(ParquetFailure::InvalidPage));
    }
    check_level_stream(levels, rows, |row| present(row).map(u8::from)).map_err(level_error)
}

/// Walk the Data Page V2 sequence of one column chunk; `validate_page` checks one page starting at
/// a row of the group and returns its row count. The pages must cover exactly `group_rows` rows.
/// `header_failure` is the failure a kind reports for an unreadable page header.
#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn validate_page_sequence(
    bytes: &[u8],
    base_offset: usize,
    start: usize,
    end: usize,
    group_rows: usize,
    header_failure: ParquetFailure,
    mut validate_page: impl FnMut(&PhysicalDataPage<'_>, usize) -> Result<usize, ColumnarError>,
) -> Result<usize, ColumnarError> {
    let mut cursor = start;
    let mut page_count = 0_usize;
    let mut page_start_row = 0_usize;
    while cursor < end {
        let page = read_data_page(bytes, base_offset, cursor, end, header_failure)?;
        let rows = validate_page(&page, page_start_row)?;
        page_start_row = page_start_row
            .checked_add(rows)
            .ok_or(ColumnarError::SizeOverflow)?;
        page_count = page_count
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
        cursor = page.end;
    }
    if cursor != end || page_start_row != group_rows {
        return Err(parquet_failure(ParquetFailure::InvalidPage));
    }
    Ok(page_count)
}

/// Require one uncompressed, statistics-free PLAIN Data Page V2 of exactly the next rows of a
/// required column; returns its row count.
pub(in crate::columnar::parquet) fn validate_page_declarations(
    header: &PageHeader,
    body_bytes: usize,
    uncompressed: usize,
    page_end: usize,
    column_end: usize,
    page_start_row: usize,
    group_rows: usize,
) -> Result<usize, ColumnarError> {
    let page = header
        .data_page_header_v2
        .as_ref()
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?;
    let rows =
        usize::try_from(page.num_rows).map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
    let values = usize::try_from(page.num_values)
        .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
    if body_bytes > MAXIMUM_PAGE_BYTES
        || body_bytes != uncompressed
        || page_end > column_end
        || header.type_ != PageType::DATA_PAGE_V2
        || header.crc.is_some()
        || header.data_page_header.is_some()
        || header.index_page_header.is_some()
        || header.dictionary_page_header.is_some()
        || page.encoding != Encoding::PLAIN
        || page.is_compressed != Some(false)
        || page.statistics.is_some()
        || rows == 0
        || rows != group_rows.saturating_sub(page_start_row).min(PAGE_ROWS)
        || values != rows
        || page.num_nulls != 0
        || page.definition_levels_byte_length != 0
        || page.repetition_levels_byte_length != 0
        || page_start_row
            .checked_add(rows)
            .is_none_or(|value| value > group_rows)
    {
        return Err(parquet_failure(ParquetFailure::InvalidPage));
    }
    Ok(rows)
}

fn validate_plain_values<R: LogicalRow>(
    bytes: &[u8],
    column: usize,
    start: usize,
    rows: usize,
    canonical: Option<&[R]>,
) -> Result<(), ColumnarError> {
    let Some(canonical) = canonical else {
        return match R::COLUMNS.get(column).map(|column| column.values) {
            Some(ColumnValues::Utf8(_)) => validate_strings(bytes, rows),
            _ => validate_fixed_width(bytes, rows, 8),
        };
    };
    let end = start.checked_add(rows).ok_or(ColumnarError::SizeOverflow)?;
    let selected = canonical
        .get(start..end)
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?;
    match R::COLUMNS.get(column).map(|column| column.values) {
        Some(ColumnValues::Utf8(get)) => validate_plain_strings(bytes, selected.iter().map(get)),
        Some(ColumnValues::UInt64(get)) => validate_plain_u64(bytes, selected.iter().map(get)),
        // Little-endian two's complement: equal bit patterns are equal values.
        Some(ColumnValues::Int64(get)) => {
            validate_plain_u64(bytes, selected.iter().map(|row| get(row) as u64))
        }
        // `validate_pages` checks optional columns itself.
        Some(ColumnValues::OptionalUInt64(_)) | None => {
            Err(parquet_failure(ParquetFailure::InvalidPage))
        }
    }
}

/// How a kind bounds the stock decoder's Arrow output for one row group; each kind keeps the bound
/// it has always charged.
#[derive(Clone, Copy)]
pub(in crate::columnar::parquet) enum GroupPeak {
    /// The decoded bytes of the group's canonical rows.
    CanonicalDecoded,
    /// The encoded bytes plus 24 bytes per row and one eight-byte offset per row and one more.
    EncodedOutput,
}

/// Re-read each preflighted row group with the stock decoder and visit every decoded row.
#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn decode_stock_groups<R: LogicalRow, S: Read + Seek + ?Sized>(
    source: &mut S,
    canonical: &[R],
    expected_schema: Schema,
    prepared_metadata: ParquetMetaData,
    retained_preflight: usize,
    group_peak: GroupPeak,
    budgets: EmbeddingColumnarBudgets,
    mut visit: impl FnMut(usize, &StockRow<'_, R>) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let stock_decode = parquet_failure(ParquetFailure::StockDecode);
    decode_row_groups(
        source,
        expected_schema,
        prepared_metadata,
        retained_preflight,
        canonical.len(),
        |group, group_start| {
            row_group_peak(group, R::COLUMNS.len(), |rows, encoded| match group_peak {
                GroupPeak::CanonicalDecoded => {
                    decoded_bytes(canonical_group(canonical, group_start, rows)?)
                }
                GroupPeak::EncodedOutput => encoded
                    .checked_add(rows.checked_mul(24).ok_or(ColumnarError::SizeOverflow)?)
                    .and_then(|value| value.checked_add(rows.checked_add(1)?.checked_mul(8)?))
                    .ok_or(ColumnarError::SizeOverflow),
            })
        },
        budgets,
        |batch, global_row| visit_stock_batch(batch, stock_decode, global_row, &mut visit),
    )
}

/// Re-read each preflighted row group with the stock decoder and visit every decoded batch with
/// the running row index. `group_peak` bounds one group, given the row index it starts at; the
/// groups must hold `expected_rows` rows in all.
#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn decode_row_groups<S: Read + Seek + ?Sized>(
    source: &mut S,
    expected_schema: Schema,
    prepared_metadata: ParquetMetaData,
    retained_preflight: usize,
    expected_rows: usize,
    group_peak: impl Fn(&RowGroupMetaData, usize) -> Result<usize, ColumnarError>,
    budgets: EmbeddingColumnarBudgets,
    mut visit_batch: impl FnMut(&RecordBatch, &mut usize) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let stock_decode = parquet_failure(ParquetFailure::StockDecode);
    let mut maximum_group_peak = 0_usize;
    let mut group_start = 0_usize;
    for group in prepared_metadata.row_groups() {
        maximum_group_peak = maximum_group_peak.max(group_peak(group, group_start)?);
        group_start = group_start
            .checked_add(usize::try_from(group.num_rows()).map_err(|_| stock_decode)?)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    if group_start != expected_rows {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    let retained = prepared_metadata
        .memory_size()
        .checked_add(maximum_group_peak)
        .and_then(|value| value.checked_add(64 * 1024))
        .ok_or(ColumnarError::SizeOverflow)?
        .max(retained_preflight);
    enforce_retained_budget(retained, budgets)?;

    let metadata = Arc::new(prepared_metadata);
    let reader_metadata = ArrowReaderMetadata::try_new(
        Arc::clone(&metadata),
        ArrowReaderOptions::new().with_schema(Arc::new(expected_schema.clone())),
    )
    .map_err(|_| stock_decode)?;
    let columns = expected_schema.fields().len();
    let mut global_row = 0_usize;
    for (group_index, group) in metadata.row_groups().iter().enumerate() {
        let rows = usize::try_from(group.num_rows()).map_err(|_| stock_decode)?;
        let (start, length) = validated_stock_group_range(group, columns)?;
        let peak = group_peak(group, global_row)?;
        enforce_row_group_budget(peak, budgets)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| ColumnarError::AllocationFailed { requested: length })?;
        bytes.resize(length, 0);
        source
            .seek(SeekFrom::Start(start))
            .and_then(|_| source.read_exact(&mut bytes))
            .map_err(|_| parquet_failure(ParquetFailure::ArtifactRead))?;
        let end = start
            .checked_add(u64::try_from(length).map_err(|_| ColumnarError::SizeOverflow)?)
            .ok_or(ColumnarError::SizeOverflow)?;
        let window = RowGroupWindow::new(start, end, Bytes::from(bytes));
        let mut reader =
            ParquetRecordBatchReaderBuilder::new_with_metadata(window, reader_metadata.clone())
                .with_row_groups(vec![group_index])
                .with_batch_size(ROW_GROUP_ROWS)
                .build()
                .map_err(|_| stock_decode)?;
        if reader.schema().as_ref() != &expected_schema {
            return Err(stock_decode);
        }
        let group_start = global_row;
        for decoded in &mut reader {
            let batch = decoded.map_err(|_| stock_decode)?;
            visit_batch(&batch, &mut global_row)?;
        }
        if global_row
            .checked_sub(group_start)
            .ok_or(ColumnarError::SizeOverflow)?
            != rows
        {
            return Err(parquet_failure(ParquetFailure::InvalidRowCount));
        }
    }
    if global_row != expected_rows {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    Ok(())
}

/// Encoded window and decoder buffers, the decoded Arrow output twice, and level workspace, given
/// the group's decoded bytes from its row count and encoded length.
pub(in crate::columnar::parquet) fn row_group_peak(
    group: &RowGroupMetaData,
    columns: usize,
    decoded: impl FnOnce(usize, usize) -> Result<usize, ColumnarError>,
) -> Result<usize, ColumnarError> {
    let (_, encoded) = validated_stock_group_range(group, columns)?;
    let rows = usize::try_from(group.num_rows())
        .map_err(|_| parquet_failure(ParquetFailure::StockDecode))?;
    let decoded = decoded(rows, encoded)?;
    encoded
        .checked_mul(2)
        .and_then(|value| value.checked_add(decoded.checked_mul(2)?))
        .and_then(|value| value.checked_add(rows.checked_mul(4)?))
        .ok_or(ColumnarError::SizeOverflow)
}

/// The canonical rows of the group of `rows` rows starting at `group_start`.
pub(in crate::columnar::parquet) fn canonical_group<T>(
    canonical: &[T],
    group_start: usize,
    rows: usize,
) -> Result<&[T], ColumnarError> {
    let group_end = group_start
        .checked_add(rows)
        .ok_or(ColumnarError::SizeOverflow)?;
    canonical
        .get(group_start..group_end)
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidRowCount))
}

/// Decoded, row-group and retained bytes the canonical writer may hold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::columnar::parquet) struct WriterEstimates {
    pub(in crate::columnar::parquet) decoded_bytes: u64,
    pub(in crate::columnar::parquet) row_group_bytes: usize,
    pub(in crate::columnar::parquet) retained_bytes: usize,
}

impl WriterEstimates {
    /// Charge the decoded, row-group and retained budgets, in that order.
    pub(in crate::columnar::parquet) fn enforce(
        self,
        budgets: EmbeddingColumnarBudgets,
    ) -> Result<(), ColumnarError> {
        enforce_decoded_budget(self.decoded_bytes, budgets)?;
        enforce_row_group_budget(self.row_group_bytes, budgets)?;
        enforce_retained_budget(self.retained_bytes, budgets)
    }
}

/// Decoded Arrow input and PLAIN value bytes of one row group.
#[derive(Clone, Copy)]
pub(in crate::columnar::parquet) struct ChunkEstimate {
    pub(in crate::columnar::parquet) decoded_bytes: usize,
    pub(in crate::columnar::parquet) input_batch_bytes: usize,
    pub(in crate::columnar::parquet) uncompressed_value_bytes: usize,
}

/// Writer estimates of the canonical rows, charging writer metadata for `metadata_columns`
/// column chunks per row group.
pub(in crate::columnar::parquet) fn writer_estimates<R: LogicalRow>(
    rows: &[R],
    metadata_columns: usize,
) -> Result<WriterEstimates, ColumnarError> {
    estimate_writer(
        rows.len(),
        R::COLUMNS.len(),
        metadata_columns,
        rows.chunks(ROW_GROUP_ROWS).map(chunk_estimate),
    )
}

fn chunk_estimate<R: LogicalRow>(chunk: &[R]) -> Result<ChunkEstimate, ColumnarError> {
    // PLAIN encodes a four-byte length before each string and eight bytes per integer; an
    // optional column encodes only its present values, and charges two bytes of definition
    // levels per validity byte.
    let fixed_row_bytes = R::COLUMNS
        .iter()
        .map(|column| match column.values {
            ColumnValues::Utf8(_) => size_of::<u32>(),
            ColumnValues::UInt64(_) | ColumnValues::Int64(_) => size_of::<u64>(),
            ColumnValues::OptionalUInt64(_) => 0,
        })
        .sum::<usize>();
    let mut plain = chunk
        .len()
        .checked_mul(fixed_row_bytes)
        .ok_or(ColumnarError::SizeOverflow)?;
    for column in R::COLUMNS {
        let bytes = match column.values {
            ColumnValues::Utf8(get) => text_bytes(chunk, get)?,
            ColumnValues::OptionalUInt64(get) => chunk
                .iter()
                .filter(|row| get(row).is_some())
                .count()
                .checked_mul(size_of::<u64>())
                .ok_or(ColumnarError::SizeOverflow)?,
            ColumnValues::UInt64(_) | ColumnValues::Int64(_) => 0,
        };
        plain = plain
            .checked_add(bytes)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    let optional_columns = R::COLUMNS.iter().filter(|column| column.nullable()).count();
    let levels = validity_bytes(chunk.len())?
        .checked_mul(2 * optional_columns)
        .ok_or(ColumnarError::SizeOverflow)?;
    let decoded = decoded_bytes(chunk)?;
    Ok(ChunkEstimate {
        decoded_bytes: decoded,
        input_batch_bytes: decoded,
        uncompressed_value_bytes: plain
            .checked_add(levels)
            .ok_or(ColumnarError::SizeOverflow)?,
    })
}

/// Writer estimates from per-row-group chunk estimates: the largest row group's input, encoder
/// workspace, retained and transient pages, plus the writer metadata of every row group.
pub(in crate::columnar::parquet) fn estimate_writer(
    row_count: usize,
    columns: usize,
    metadata_columns: usize,
    chunks: impl Iterator<Item = Result<ChunkEstimate, ColumnarError>>,
) -> Result<WriterEstimates, ColumnarError> {
    let mut decoded = 0_u64;
    let mut maximum_input = 0_usize;
    let mut maximum_plain = 0_usize;
    for chunk in chunks {
        let chunk = chunk?;
        decoded = decoded
            .checked_add(
                u64::try_from(chunk.decoded_bytes).map_err(|_| ColumnarError::SizeOverflow)?,
            )
            .ok_or(ColumnarError::SizeOverflow)?;
        maximum_input = maximum_input.max(chunk.input_batch_bytes);
        maximum_plain = maximum_plain.max(chunk.uncompressed_value_bytes);
    }
    let group_rows = row_count.min(ROW_GROUP_ROWS);
    let page_overhead = group_rows
        .checked_mul(columns)
        .and_then(|value| value.checked_mul(1024 + 4 * size_of::<Bytes>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    // All leaves are required, so Data Page V2 level byte lengths are exactly zero. The encoder
    // workspace is still charged because the writer constructs level state.
    let encoder_workspace = group_rows
        .checked_mul(16)
        .ok_or(ColumnarError::SizeOverflow)?;
    let retained_chunks = maximum_plain
        .checked_mul(2)
        .and_then(|value| value.checked_add(page_overhead))
        .ok_or(ColumnarError::SizeOverflow)?;
    let page_transient = maximum_plain
        .checked_mul(4)
        .ok_or(ColumnarError::SizeOverflow)?;
    let row_group_bytes = maximum_input
        .checked_add(encoder_workspace)
        .and_then(|value| value.checked_add(retained_chunks))
        .and_then(|value| value.checked_add(page_transient))
        .and_then(|value| value.checked_add(WRITER_FIXED_RETAINED_BYTES))
        .ok_or(ColumnarError::SizeOverflow)?;
    let metadata = estimate_metadata_retained_bytes_for_columns(
        row_count.div_ceil(ROW_GROUP_ROWS),
        metadata_columns,
    )
    .map_err(|_| ColumnarError::SizeOverflow)?;
    let retained_bytes = row_group_bytes
        .checked_add(metadata)
        .ok_or(ColumnarError::SizeOverflow)?
        .max(
            metadata
                .checked_add(WRITER_FIXED_RETAINED_BYTES)
                .ok_or(ColumnarError::SizeOverflow)?,
        );
    Ok(WriterEstimates {
        decoded_bytes: decoded,
        row_group_bytes,
        retained_bytes,
    })
}

/// Encode the canonical rows of a profile under `root`.
pub(in crate::columnar::parquet) fn write_rows<R: LogicalRow>(
    output: &mut (dyn Write + Send),
    schema: Schema,
    properties: WriterProperties,
    root: &str,
    rows: &[R],
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    write_row_groups(
        output,
        Arc::new(schema),
        properties,
        root,
        rows.len(),
        budgets,
        |schema, start, end| {
            let batch = rows.get(start..end).ok_or(ColumnarError::SizeOverflow)?;
            build_record_batch(schema, batch, ColumnarError::ParquetWriter)
        },
    )
}

/// Encode `row_count` rows in public batches under `root`.
pub(in crate::columnar::parquet) fn write_row_groups<F>(
    output: &mut (dyn Write + Send),
    schema: Arc<Schema>,
    properties: WriterProperties,
    root: &str,
    row_count: usize,
    budgets: EmbeddingColumnarBudgets,
    mut build_batch: F,
) -> Result<SpatialColumnarWriteSummary, ColumnarError>
where
    F: FnMut(&Schema, usize, usize) -> Result<RecordBatch, ColumnarError>,
{
    let options = ArrowWriterOptions::new()
        .with_properties(properties)
        .with_skip_arrow_metadata(true)
        .with_schema_root(root.to_owned());
    let mut sink = ParquetDigestingWriter::new(output, budgets.maximum_file_bytes());
    let write_result = (|| {
        let mut writer = ArrowWriter::try_new_with_options(&mut sink, Arc::clone(&schema), options)
            .map_err(|_| ColumnarError::ParquetWriter)?;
        let mut start = 0_usize;
        while start < row_count {
            let end = start
                .checked_add(PUBLIC_BATCH_ROWS)
                .map(|value| value.min(row_count))
                .ok_or(ColumnarError::SizeOverflow)?;
            writer
                .write(&build_batch(&schema, start, end)?)
                .map_err(|_| ColumnarError::ParquetWriter)?;
            start = end;
        }
        let footer = ParquetDigestingWriter::profile_footer(writer)?;
        sink.write_footer(&footer)
    })();
    if let Some(observed) = sink.budget_exceeded() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    write_result?;
    let (digest, encoded_len) = sink.finish();
    Ok(SpatialColumnarWriteSummary::new(
        digest,
        encoded_len,
        u64::try_from(row_count).map_err(|_| ColumnarError::SizeOverflow)?,
    ))
}
