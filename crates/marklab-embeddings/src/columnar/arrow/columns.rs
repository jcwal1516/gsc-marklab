use std::{
    io::{Read, Seek},
    mem::size_of,
    ops::Range,
};

use arrow::{datatypes::Schema, record_batch::RecordBatch};
use arrow_ipc::{reader::FileReaderBuilder, Endianness, Precision, Type};

use super::physical::{
    align, checked_range, decode_record_batch_message, nonnegative_i64, validate_int64_field,
    validate_record_batch_features, validate_required_utf8_field, validity_bytes, BufferLength,
};
use super::profile::{
    arrow_failure, ALIGNMENT, MAXIMUM_APPLICATION_METADATA_BYTES, MAXIMUM_DIMENSION,
    MAXIMUM_MESSAGE_BYTES, RECORD_BATCH_ROWS,
};
use crate::columnar::{
    enforce_retained_budget,
    logical::{
        decoded_bytes, text_bytes, validate_metadata_entries, visit_stock_batch, ColumnValues,
        LogicalColumn, LogicalRow,
    },
    ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
};

/// Body buffers of one column: validity, then offsets and text, or the fixed-width values.
fn column_buffers<R>(column: &LogicalColumn<R>) -> usize {
    match column.values {
        ColumnValues::Utf8(_) => 3,
        ColumnValues::UInt64(_) | ColumnValues::Int64(_) | ColumnValues::OptionalUInt64(_) => 2,
    }
}

pub(crate) fn buffer_count<R: LogicalRow>() -> usize {
    R::COLUMNS.iter().map(column_buffers).sum()
}

pub(crate) fn validate_schema<R: LogicalRow>(
    schema: arrow_ipc::Schema<'_>,
    metadata: &[(String, String)],
) -> Result<(), ColumnarError> {
    validate_fields::<R>(schema)?;
    validate_schema_metadata(schema, metadata)
}

pub(crate) fn validate_fields<R: LogicalRow>(
    schema: arrow_ipc::Schema<'_>,
) -> Result<(), ColumnarError> {
    let fields = schema_fields(schema, R::COLUMNS.len())?;
    for (index, column) in R::COLUMNS.iter().enumerate() {
        match column.values {
            ColumnValues::Utf8(_) => validate_required_utf8_field(fields.get(index), column.name)?,
            ColumnValues::UInt64(_) => {
                validate_int64_field(fields.get(index), column.name, false, false)?
            }
            ColumnValues::Int64(_) => {
                validate_int64_field(fields.get(index), column.name, false, true)?
            }
            ColumnValues::OptionalUInt64(_) => {
                validate_int64_field(fields.get(index), column.name, true, false)?
            }
        }
    }
    Ok(())
}

pub(crate) fn schema_fields(
    schema: arrow_ipc::Schema<'_>,
    columns: usize,
) -> Result<
    flatbuffers::Vector<'_, flatbuffers::ForwardsUOffset<arrow_ipc::Field<'_>>>,
    ColumnarError,
> {
    validate_schema_features(schema)?;
    let fields = schema
        .fields()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidSchema))?;
    if fields.len() != columns {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    Ok(fields)
}

pub(crate) fn validate_schema_features(schema: arrow_ipc::Schema<'_>) -> Result<(), ColumnarError> {
    if schema.endianness() != Endianness::Little
        || schema
            .features()
            .is_some_and(|features| !features.is_empty())
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    Ok(())
}

pub(crate) fn validate_schema_metadata(
    schema: arrow_ipc::Schema<'_>,
    metadata: &[(String, String)],
) -> Result<(), ColumnarError> {
    let failure = arrow_failure(ArrowIpcFailure::InvalidApplicationMetadata);
    let entries = schema.custom_metadata().ok_or(failure)?;
    validate_metadata_entries(
        entries.iter().map(|entry| (entry.key(), entry.value())),
        metadata,
        MAXIMUM_APPLICATION_METADATA_BYTES,
        failure,
    )
}

/// IPC alignment and message overhead count toward the batch bound but not decoded bytes.
pub(crate) fn writer_estimates<R: LogicalRow>(rows: &[R]) -> Result<(u64, usize), ColumnarError> {
    let padding = buffer_count::<R>()
        .checked_mul(ALIGNMENT - 1)
        .ok_or(ColumnarError::SizeOverflow)?;
    let mut decoded = 0_u64;
    let mut maximum_batch = 0_usize;
    for block in rows.chunks(RECORD_BATCH_ROWS) {
        let bytes = decoded_bytes(block)?;
        decoded = decoded
            .checked_add(u64::try_from(bytes).map_err(|_| ColumnarError::SizeOverflow)?)
            .ok_or(ColumnarError::SizeOverflow)?;
        maximum_batch = maximum_batch.max(
            bytes
                .checked_add(padding)
                .and_then(|value| value.checked_add(MAXIMUM_MESSAGE_BYTES))
                .ok_or(ColumnarError::SizeOverflow)?,
        );
    }
    Ok((decoded, maximum_batch))
}

#[derive(Clone, Copy)]
pub(crate) struct BodyChecks {
    pub(crate) bitmaps_first: bool,
    pub(crate) negative_offset: ArrowIpcFailure,
    pub(crate) padding: BitmapPadding,
}

#[derive(Clone, Copy)]
pub(crate) enum BitmapPadding {
    Clear,
    /// A column without nulls fills whole bytes, padding included.
    SetWithoutNulls,
}

pub(crate) fn validate_record_message<R: LogicalRow>(
    message_bytes: &[u8],
    body: &[u8],
    declared_body_len: i64,
    canonical: &[R],
    start: usize,
    rows: usize,
    checks: BodyChecks,
) -> Result<u64, ColumnarError> {
    let batch = decode_record_rows(message_bytes, body, declared_body_len, rows)?;
    let selected = canonical
        .get(checked_range(start, rows)?)
        .ok_or(ColumnarError::SizeOverflow)?;
    let nodes = batch
        .nodes()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidFieldNodes))?;
    if nodes.len() != R::COLUMNS.len()
        || nodes.iter().zip(R::COLUMNS).any(|(node, column)| {
            let nulls = match column.values {
                ColumnValues::OptionalUInt64(get) => {
                    selected.iter().filter(|row| get(row).is_none()).count()
                }
                _ => 0,
            };
            usize::try_from(node.length()).ok() != Some(rows)
                || usize::try_from(node.null_count()).ok() != Some(nulls)
        })
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidFieldNodes));
    }
    let buffers = batch
        .buffers()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidBuffers))?;
    if buffers.len() != buffer_count::<R>() {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    let lengths = expected_lengths(selected)?;
    let ranges = validate_ranges(buffers, body, &lengths)?;
    validate_rows(body, &ranges, selected, checks)?;
    charged_bytes(&lengths)
}

pub(crate) fn decode_record_rows<'a>(
    message_bytes: &'a [u8],
    body: &[u8],
    declared_body_len: i64,
    rows: usize,
) -> Result<arrow_ipc::RecordBatch<'a>, ColumnarError> {
    let batch = decode_record_batch_message(message_bytes, body, declared_body_len)?;
    validate_record_batch_features(batch)?;
    if nonnegative_i64(batch.length(), ArrowIpcFailure::InvalidRowCount)? != rows
        || rows == 0
        || rows > RECORD_BATCH_ROWS
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    Ok(batch)
}

pub(crate) fn charged_bytes(lengths: &[BufferLength]) -> Result<u64, ColumnarError> {
    lengths.iter().try_fold(0_u64, |total, length| {
        total
            .checked_add(
                u64::try_from(length.decoded_bytes()).map_err(|_| ColumnarError::SizeOverflow)?,
            )
            .ok_or(ColumnarError::SizeOverflow)
    })
}

fn expected_lengths<R: LogicalRow>(selected: &[R]) -> Result<Vec<BufferLength>, ColumnarError> {
    let rows = selected.len();
    let validity = BufferLength::Validity(validity_bytes(rows)?);
    let offsets = rows
        .checked_add(1)
        .and_then(|value| value.checked_mul(size_of::<i32>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let values = rows
        .checked_mul(size_of::<u64>())
        .ok_or(ColumnarError::SizeOverflow)?;
    let mut lengths = Vec::with_capacity(buffer_count::<R>());
    for column in R::COLUMNS {
        lengths.push(validity);
        match column.values {
            ColumnValues::Utf8(get) => {
                lengths.push(BufferLength::Exact(offsets));
                lengths.push(BufferLength::Exact(text_bytes(selected, get)?));
            }
            ColumnValues::UInt64(_) | ColumnValues::Int64(_) | ColumnValues::OptionalUInt64(_) => {
                lengths.push(BufferLength::Exact(values))
            }
        }
    }
    Ok(lengths)
}

pub(crate) fn validate_embedding_field(
    embedding: arrow_ipc::Field<'_>,
    expected: Option<u32>,
) -> Result<u32, ColumnarError> {
    let invalid = || arrow_failure(ArrowIpcFailure::InvalidSchema);
    if embedding.name() != Some("embedding")
        || embedding.nullable()
        || embedding.dictionary().is_some()
        || embedding
            .custom_metadata()
            .is_some_and(|metadata| !metadata.is_empty())
        || embedding.type_type() != Type::FixedSizeList
    {
        return Err(invalid());
    }
    let dimension = embedding
        .type_as_fixed_size_list()
        .and_then(|list| u32::try_from(list.listSize()).ok())
        .ok_or_else(invalid)?;
    let allowed = match expected {
        Some(expected) => dimension == expected,
        None => (1..=MAXIMUM_DIMENSION).contains(&dimension),
    };
    if !allowed {
        return Err(invalid());
    }
    let children = embedding.children().ok_or_else(invalid)?;
    if children.len() != 1 {
        return Err(invalid());
    }
    let item = children.get(0);
    if item.name() != Some("item")
        || item.nullable()
        || item.dictionary().is_some()
        || item
            .custom_metadata()
            .is_some_and(|metadata| !metadata.is_empty())
        || item.children().is_some_and(|children| !children.is_empty())
        || item.type_type() != Type::FloatingPoint
        || item
            .type_as_floating_point()
            .is_none_or(|floating| floating.precision() != Precision::SINGLE)
    {
        return Err(invalid());
    }
    Ok(dimension)
}

pub(crate) fn validate_ranges(
    buffers: flatbuffers::Vector<'_, arrow_ipc::Buffer>,
    body: &[u8],
    lengths: &[BufferLength],
) -> Result<Vec<Range<usize>>, ColumnarError> {
    let mut ranges = Vec::new();
    ranges
        .try_reserve_exact(buffers.len())
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: buffers.len().saturating_mul(size_of::<Range<usize>>()),
        })?;
    let mut next = 0_usize;
    for (buffer, expected) in buffers.iter().zip(lengths) {
        let offset = nonnegative_i64(buffer.offset(), ArrowIpcFailure::InvalidBuffers)?;
        let length = nonnegative_i64(buffer.length(), ArrowIpcFailure::InvalidBuffers)?;
        let aligned = align(next)?;
        if offset != aligned || offset % ALIGNMENT != 0 || !expected.accepts(length) {
            return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
        }
        if offset > body.len() || body[next..offset].iter().any(|byte| *byte != 0) {
            return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
        }
        let end = offset
            .checked_add(length)
            .ok_or(ColumnarError::SizeOverflow)?;
        if end > body.len() {
            return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
        }
        ranges.push(offset..end);
        next = end;
    }
    let aligned = align(next)?;
    if aligned != body.len() || body[next..aligned].iter().any(|byte| *byte != 0) {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    Ok(ranges)
}

/// Bitmap order fixes error precedence. Optional columns validate all bitmaps before values.
fn validate_rows<R: LogicalRow>(
    body: &[u8],
    ranges: &[Range<usize>],
    selected: &[R],
    checks: BodyChecks,
) -> Result<(), ColumnarError> {
    let buffer = |at: usize| &body[ranges[at].clone()];
    let wrong = ArrowIpcFailure::InvalidCanonicalRows;
    let columns = || {
        R::COLUMNS.iter().scan(0_usize, |next, column| {
            let first = *next;
            *next += column_buffers(column);
            Some((first, column))
        })
    };
    let required = || columns().filter(|(_, column)| !column.nullable());
    if checks.bitmaps_first {
        for (first, _) in required() {
            validate_all_valid(buffer(first))?;
        }
    }
    for (first, column) in required() {
        if !checks.bitmaps_first {
            validate_all_valid(buffer(first))?;
        }
        let values = buffer(first + 1);
        match column.values {
            ColumnValues::Utf8(get) => validate_utf8(
                values,
                buffer(first + 2),
                selected.iter().map(get),
                checks.negative_offset,
            )?,
            ColumnValues::UInt64(get) => validate_u64(values, selected.iter().map(get), wrong)?,
            ColumnValues::Int64(get) => {
                validate_u64(values, selected.iter().map(|row| get(row) as u64), wrong)?
            }
            ColumnValues::OptionalUInt64(_) => {}
        }
    }
    let optional = || {
        columns().filter_map(|(first, column)| match column.values {
            ColumnValues::OptionalUInt64(get) => Some((first, get)),
            _ => None,
        })
    };
    for (first, get) in optional() {
        validate_optional_bitmap(
            buffer(first),
            selected.len(),
            |row| get(&selected[row]).is_some(),
            checks.padding,
        )?;
    }
    for (first, get) in optional() {
        validate_u64(
            buffer(first + 1),
            selected.iter().map(|row| get(row).unwrap_or(0)),
            wrong,
        )?;
    }
    Ok(())
}

pub(crate) fn validate_optional_bitmap(
    bitmap: &[u8],
    rows: usize,
    present: impl Fn(usize) -> bool,
    padding: BitmapPadding,
) -> Result<(), ColumnarError> {
    let without_nulls = (0..rows).all(&present);
    if bitmap.is_empty() && without_nulls {
        return Ok(());
    }
    let padded = without_nulls && matches!(padding, BitmapPadding::SetWithoutNulls);
    if bitmap.len() != validity_bytes(rows)? {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    for (index, observed) in bitmap.iter().enumerate() {
        let expected = (0..8).fold(0_u8, |byte, bit| {
            let row = index * 8 + bit;
            let set = if row < rows { present(row) } else { padded };
            byte | (u8::from(set) << bit)
        });
        if *observed != expected {
            return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
        }
    }
    Ok(())
}

pub(crate) fn validate_all_valid(bitmap: &[u8]) -> Result<(), ColumnarError> {
    if bitmap.iter().any(|byte| *byte != u8::MAX) {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    Ok(())
}

pub(crate) fn validate_utf8<'a>(
    offsets: &[u8],
    values: &[u8],
    expected: impl Iterator<Item = &'a str>,
    negative_offset: ArrowIpcFailure,
) -> Result<(), ColumnarError> {
    let offset_at = |at: usize| {
        usize::try_from(read_i32(offsets, at)?).map_err(|_| arrow_failure(negative_offset))
    };
    let mut offset = 0_usize;
    let mut count = 0_usize;
    for (index, value) in expected.enumerate() {
        let at = index
            .checked_mul(size_of::<i32>())
            .ok_or(ColumnarError::SizeOverflow)?;
        if offset_at(at)? != offset {
            return Err(arrow_failure(ArrowIpcFailure::InvalidCanonicalRows));
        }
        let end = offset
            .checked_add(value.len())
            .ok_or(ColumnarError::SizeOverflow)?;
        if values.get(offset..end) != Some(value.as_bytes()) {
            return Err(arrow_failure(ArrowIpcFailure::InvalidCanonicalRows));
        }
        offset = end;
        count = index.checked_add(1).ok_or(ColumnarError::SizeOverflow)?;
    }
    let terminal = count
        .checked_mul(size_of::<i32>())
        .ok_or(ColumnarError::SizeOverflow)?;
    if offset_at(terminal)? != offset
        || terminal.checked_add(size_of::<i32>()) != Some(offsets.len())
        || offset != values.len()
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidCanonicalRows));
    }
    Ok(())
}

pub(crate) fn validate_u64(
    bytes: &[u8],
    expected: impl Iterator<Item = u64>,
    wrong_value: ArrowIpcFailure,
) -> Result<(), ColumnarError> {
    let mut count = 0_usize;
    for (index, expected) in expected.enumerate() {
        let at = index
            .checked_mul(size_of::<u64>())
            .ok_or(ColumnarError::SizeOverflow)?;
        let end = at
            .checked_add(size_of::<u64>())
            .ok_or(ColumnarError::SizeOverflow)?;
        let observed = u64::from_le_bytes(
            bytes
                .get(at..end)
                .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidBuffers))?
                .try_into()
                .map_err(|_| arrow_failure(ArrowIpcFailure::InvalidBuffers))?,
        );
        if observed != expected {
            return Err(arrow_failure(wrong_value));
        }
        count = index + 1;
    }
    if bytes.len()
        != count
            .checked_mul(size_of::<u64>())
            .ok_or(ColumnarError::SizeOverflow)?
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    Ok(())
}

fn read_i32(bytes: &[u8], at: usize) -> Result<i32, ColumnarError> {
    let end = at
        .checked_add(size_of::<i32>())
        .ok_or(ColumnarError::SizeOverflow)?;
    Ok(i32::from_le_bytes(
        bytes
            .get(at..end)
            .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidBuffers))?
            .try_into()
            .map_err(|_| arrow_failure(ArrowIpcFailure::InvalidBuffers))?,
    ))
}

/// Reader state beyond preflight and the largest batch.
pub(crate) const STOCK_RESERVE_BYTES: usize = 64 * 1024;

pub(crate) fn decode_stock_rows<R: LogicalRow, S: Read + Seek>(
    source: S,
    canonical: &[R],
    expected_schema: impl FnOnce() -> Result<Schema, ColumnarError>,
    retained_preflight: usize,
    maximum_batch_decoded: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let stock_decode = arrow_failure(ArrowIpcFailure::StockDecode);
    decode_stock_batches(
        source,
        expected_schema,
        retained_preflight,
        maximum_batch_decoded,
        STOCK_RESERVE_BYTES,
        canonical.len(),
        budgets,
        |batch, global_row| {
            visit_stock_batch::<R>(batch, stock_decode, global_row, |index, row| {
                let expected = canonical
                    .get(index)
                    .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidRowCount))?;
                if !row.matches(expected) {
                    return Err(arrow_failure(ArrowIpcFailure::InvalidCanonicalRows));
                }
                Ok(())
            })
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_stock_batches<S: Read + Seek>(
    source: S,
    expected_schema: impl FnOnce() -> Result<Schema, ColumnarError>,
    retained_preflight: usize,
    maximum_batch_decoded: usize,
    reserve: usize,
    expected_rows: usize,
    budgets: EmbeddingColumnarBudgets,
    mut visit_batch: impl FnMut(&RecordBatch, &mut usize) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let retained = retained_preflight
        .checked_add(maximum_batch_decoded)
        .and_then(|value| value.checked_add(reserve))
        .ok_or(ColumnarError::SizeOverflow)?;
    enforce_retained_budget(retained, budgets)?;
    let expected_schema = expected_schema()?;
    let stock_decode = arrow_failure(ArrowIpcFailure::StockDecode);
    let mut reader = FileReaderBuilder::new()
        .with_max_footer_fb_depth(8)
        .with_max_footer_fb_tables(32)
        .build(source)
        .map_err(|_| stock_decode)?;
    if reader.schema().as_ref() != &expected_schema || !reader.custom_metadata().is_empty() {
        return Err(stock_decode);
    }
    let mut global_row = 0_usize;
    for decoded in &mut reader {
        let batch = decoded.map_err(|_| stock_decode)?;
        visit_batch(&batch, &mut global_row)?;
    }
    if global_row != expected_rows {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_optional_bitmap_may_be_empty_only_without_nulls() {
        let invalid = Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
        for (bitmap, rows, padding, expected) in [
            (&[][..], 1, BitmapPadding::Clear, Ok(())),
            (&[0b01], 2, BitmapPadding::Clear, Ok(())),
            (&[], 2, BitmapPadding::Clear, invalid),
            (&[0b11], 2, BitmapPadding::Clear, invalid),
            (&[], 1, BitmapPadding::SetWithoutNulls, Ok(())),
            (&[0xff], 1, BitmapPadding::SetWithoutNulls, Ok(())),
            (&[0b01], 1, BitmapPadding::SetWithoutNulls, invalid),
            (&[], 2, BitmapPadding::SetWithoutNulls, invalid),
        ] {
            // Only the first row has a value.
            assert_eq!(
                validate_optional_bitmap(bitmap, rows, |row| row == 0, padding),
                expected,
                "{bitmap:?}, {rows} rows"
            );
        }
    }
}
