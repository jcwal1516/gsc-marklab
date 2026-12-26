use std::{
    io::{Read, Seek, Write},
    sync::Arc,
};

use arrow::{datatypes::Schema, record_batch::RecordBatch};
use marklab_parquet::{ArrowWriter, ParquetMetaData, WriterProperties};

use super::{
    compact::CompactLimits,
    format::{
        ColumnMetaData, Encoding, FieldRepetitionType, FileMetaData, PageHeader, PageType,
        SchemaElement, Type,
    },
    levels::check_level_stream,
    memory::{decode_peak, estimate_writer, GroupInput, WriterEstimates},
    physical::{
        decode_metadata, level_error, parquet_failure, read_bytes_at, read_data_page, read_footer,
        validate_fixed_width, validate_plain_strings, validate_plain_u64, validate_row_group_tree,
        validate_strings, visit_row_groups, PhysicalDataPage, RawFooter,
    },
    preflight::footer_compact_limits_with_metadata,
    profile::{
        MAXIMUM_APPLICATION_METADATA_BYTES, MAXIMUM_FOOTER_BYTES, MAXIMUM_PAGE_BYTES, PAGE_ROWS,
        PUBLIC_BATCH_ROWS, ROW_GROUP_ROWS,
    },
    schema::{is_flat_group, is_required_i64, is_required_utf8, is_unsigned_u64},
    writer::ParquetDigestingWriter,
};
use crate::columnar::{
    enforce_retained_budget,
    logical::{
        arrow_fields, build_record_batch, decoded_bytes, validate_metadata_entries,
        visit_stock_batch, ColumnValues, LogicalColumn, LogicalRow, StockRow,
    },
    ColumnarError, EmbeddingColumnarBudgets, ParquetFailure, SpatialColumnarWriteSummary,
};

pub(in crate::columnar::parquet) const MAXIMUM_PROFILE_COLUMNS: usize = 6;

fn physical_type<R>(column: &LogicalColumn<R>) -> Type {
    match column.values {
        ColumnValues::Utf8(_) => Type::BYTE_ARRAY,
        ColumnValues::UInt64(_) | ColumnValues::Int64(_) | ColumnValues::OptionalUInt64(_) => {
            Type::INT64
        }
    }
}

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

pub(in crate::columnar::parquet) fn column_profile<R: LogicalRow>(
    index: usize,
) -> Result<(Type, &'static str), ColumnarError> {
    R::COLUMNS
        .get(index)
        .map(|column| (physical_type(column), column.name))
        .ok_or_else(|| parquet_failure(ParquetFailure::InvalidRowGroup))
}

#[derive(Clone, Copy)]
pub(in crate::columnar::parquet) enum FooterLimits {
    PerColumn,
    PerRowGroup,
}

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

pub(in crate::columnar::parquet) struct PreparedProfile {
    pub(in crate::columnar::parquet) metadata: ParquetMetaData,
    pub(in crate::columnar::parquet) retained_preflight_bytes: usize,
    pub(in crate::columnar::parquet) row_group_count: usize,
}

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
        raw,
        footer_start,
        raw_retained,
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
    let mut retained = raw_retained;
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
    let metadata = decode_metadata(raw)?;
    Ok(PreparedProfile {
        metadata,
        retained_preflight_bytes: retained,
        row_group_count,
    })
}

/// The raw footer stays live while each chunk is read.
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
    read_bytes_at(reader, start as u64, chunk_len)
}

/// Without canonical rows, validate only PLAIN encoding and the supplied presence pattern.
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

pub(in crate::columnar::parquet) fn no_presence(_row: usize) -> Option<bool> {
    None
}

/// Returns row count, null count and definition-level bytes for a statistics-free PLAIN Data
/// Page V2.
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
        Some(ColumnValues::Int64(get)) => {
            validate_plain_u64(bytes, selected.iter().map(|row| get(row) as u64))
        }
        // `validate_pages` checks optional columns itself.
        Some(ColumnValues::OptionalUInt64(_)) | None => {
            Err(parquet_failure(ParquetFailure::InvalidPage))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn decode_groups<R: LogicalRow, S: Read + Seek + ?Sized>(
    source: &mut S,
    canonical: &[R],
    expected_schema: Schema,
    prepared_metadata: ParquetMetaData,
    retained_preflight: usize,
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
        budgets,
        |batch, global_row| visit_stock_batch(batch, stock_decode, global_row, &mut visit),
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn decode_row_groups<S: Read + Seek + ?Sized>(
    source: &mut S,
    expected_schema: Schema,
    prepared_metadata: ParquetMetaData,
    retained_preflight: usize,
    expected_rows: usize,
    budgets: EmbeddingColumnarBudgets,
    visit_batch: impl FnMut(&RecordBatch, &mut usize) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let retained = decode_peak(&prepared_metadata, &expected_schema, 0)?.max(retained_preflight);
    enforce_retained_budget(retained, budgets)?;

    let global_row = visit_row_groups(
        source,
        &prepared_metadata,
        expected_schema,
        budgets,
        visit_batch,
    )?;
    if global_row != expected_rows {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    Ok(())
}

pub(in crate::columnar::parquet) fn writer_estimates<R: LogicalRow>(
    rows: &[R],
) -> Result<WriterEstimates, ColumnarError> {
    estimate_writer(
        &Schema::new(arrow_fields::<R>()),
        rows.len(),
        rows.chunks(ROW_GROUP_ROWS).map(|group| {
            Ok(GroupInput {
                bytes: decoded_bytes(group)?,
                vector_bytes: 0,
            })
        }),
    )
}

pub(in crate::columnar::parquet) fn write_rows<R: LogicalRow>(
    output: &mut (dyn Write + Send),
    schema: Schema,
    properties: WriterProperties,
    rows: &[R],
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    write_row_groups(
        output,
        Arc::new(schema),
        properties,
        rows.len(),
        budgets,
        |schema, start, end| {
            let batch = rows.get(start..end).ok_or(ColumnarError::SizeOverflow)?;
            build_record_batch(schema, batch, ColumnarError::ParquetWriter)
        },
    )
}

pub(in crate::columnar::parquet) fn write_row_groups<F>(
    output: &mut (dyn Write + Send),
    schema: Arc<Schema>,
    properties: WriterProperties,
    row_count: usize,
    budgets: EmbeddingColumnarBudgets,
    mut build_batch: F,
) -> Result<SpatialColumnarWriteSummary, ColumnarError>
where
    F: FnMut(&Schema, usize, usize) -> Result<RecordBatch, ColumnarError>,
{
    let mut sink = ParquetDigestingWriter::new(output, budgets.maximum_file_bytes());
    let write_result = (|| {
        let mut writer = ArrowWriter::try_new(&mut sink, Arc::clone(&schema), Some(properties))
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
        writer.close().map_err(|_| ColumnarError::ParquetWriter)?;
        sink.require_footer_within(MAXIMUM_FOOTER_BYTES)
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
