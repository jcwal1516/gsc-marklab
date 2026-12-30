//! Arrow IPC and Parquet derive schemas, manifests, batches, byte charges and decoder checks
//! from one column declaration. Physical framing and preflight remain format-specific.

use std::{marker::PhantomData, mem::size_of, sync::Arc};

use arrow::{
    array::{
        Array, ArrayRef, FixedSizeListBuilder, Float32Builder, Int64Array, Int64Builder,
        StringArray, StringBuilder, UInt64Array, UInt64Builder,
    },
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use marklab_project::{TableColumn, TableColumnType, TableManifestError, TableScalarType};

use super::ColumnarError;
use crate::EmbeddingStatus;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ColumnRole {
    /// Part of the primary key, in column order.
    Key,
    Value,
}

pub(crate) enum ColumnValues<R> {
    Utf8(fn(&R) -> &str),
    UInt64(fn(&R) -> u64),
    Int64(fn(&R) -> i64),
    OptionalUInt64(fn(&R) -> Option<u64>),
}

impl<R> Clone for ColumnValues<R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R> Copy for ColumnValues<R> {}

pub(crate) struct LogicalColumn<R> {
    pub(crate) name: &'static str,
    pub(crate) role: ColumnRole,
    pub(crate) values: ColumnValues<R>,
}

impl<R> LogicalColumn<R> {
    pub(crate) const fn utf8(name: &'static str, role: ColumnRole, get: fn(&R) -> &str) -> Self {
        Self {
            name,
            role,
            values: ColumnValues::Utf8(get),
        }
    }

    pub(crate) const fn uint64(name: &'static str, role: ColumnRole, get: fn(&R) -> u64) -> Self {
        Self {
            name,
            role,
            values: ColumnValues::UInt64(get),
        }
    }

    pub(crate) const fn int64(name: &'static str, role: ColumnRole, get: fn(&R) -> i64) -> Self {
        Self {
            name,
            role,
            values: ColumnValues::Int64(get),
        }
    }

    pub(crate) const fn optional_uint64(
        name: &'static str,
        role: ColumnRole,
        get: fn(&R) -> Option<u64>,
    ) -> Self {
        Self {
            name,
            role,
            values: ColumnValues::OptionalUInt64(get),
        }
    }

    pub(crate) const fn nullable(&self) -> bool {
        matches!(self.values, ColumnValues::OptionalUInt64(_))
    }
}

pub(crate) trait LogicalRow: Sized + 'static {
    /// Columns in physical order.
    const COLUMNS: &'static [LogicalColumn<Self>];
}

pub(crate) fn arrow_fields<R: LogicalRow>() -> Vec<Field> {
    R::COLUMNS
        .iter()
        .map(|column| {
            let data_type = match column.values {
                ColumnValues::Utf8(_) => DataType::Utf8,
                ColumnValues::UInt64(_) | ColumnValues::OptionalUInt64(_) => DataType::UInt64,
                ColumnValues::Int64(_) => DataType::Int64,
            };
            Field::new(column.name, data_type, column.nullable())
        })
        .collect()
}

pub(crate) fn manifest_columns<R: LogicalRow>(
) -> Result<(Vec<TableColumn>, Vec<String>), TableManifestError> {
    let columns = R::COLUMNS
        .iter()
        .map(|column| {
            let scalar = match column.values {
                ColumnValues::Utf8(_) => TableScalarType::Utf8,
                ColumnValues::UInt64(_) | ColumnValues::OptionalUInt64(_) => TableScalarType::U64,
                ColumnValues::Int64(_) => TableScalarType::I64,
            };
            TableColumn::new(
                column.name,
                TableColumnType::Scalar(scalar),
                column.nullable(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let key = R::COLUMNS
        .iter()
        .filter(|column| column.role == ColumnRole::Key)
        .map(|column| column.name.to_owned())
        .collect();
    Ok((columns, key))
}

pub(crate) fn text_bytes<R>(rows: &[R], get: fn(&R) -> &str) -> Result<usize, ColumnarError> {
    rows.iter().try_fold(0_usize, |total, row| {
        total
            .checked_add(get(row).len())
            .ok_or(ColumnarError::SizeOverflow)
    })
}

pub(crate) fn decoded_bytes<R: LogicalRow>(rows: &[R]) -> Result<usize, ColumnarError> {
    let mut text = 0_usize;
    let mut utf8_columns = 0_usize;
    let mut integer_columns = 0_usize;
    for column in R::COLUMNS {
        match column.values {
            ColumnValues::Utf8(get) => {
                utf8_columns += 1;
                text = text
                    .checked_add(text_bytes(rows, get)?)
                    .ok_or(ColumnarError::SizeOverflow)?;
            }
            ColumnValues::UInt64(_) | ColumnValues::Int64(_) | ColumnValues::OptionalUInt64(_) => {
                integer_columns += 1
            }
        }
    }
    decoded_spatial_chunk_bytes(rows.len(), utf8_columns, text, integer_columns)
}

pub(crate) fn aggregate_decoded_bytes<R: LogicalRow>(
    rows: &[R],
    block_rows: usize,
) -> Result<u64, ColumnarError> {
    sum_blocks(rows, block_rows, decoded_bytes)
}

pub(crate) fn sum_blocks<R>(
    rows: &[R],
    block_rows: usize,
    bytes: impl Fn(&[R]) -> Result<usize, ColumnarError>,
) -> Result<u64, ColumnarError> {
    rows.chunks(block_rows).try_fold(0_u64, |total, block| {
        total
            .checked_add(u64::try_from(bytes(block)?).map_err(|_| ColumnarError::SizeOverflow)?)
            .ok_or(ColumnarError::SizeOverflow)
    })
}

pub(crate) fn decoded_spatial_chunk_bytes(
    rows: usize,
    utf8_columns: usize,
    text_bytes: usize,
    i64_columns: usize,
) -> Result<usize, ColumnarError> {
    let validity = rows
        .checked_add(7)
        .map(|value| value / 8)
        .ok_or(ColumnarError::SizeOverflow)?;
    let offsets = rows
        .checked_add(1)
        .and_then(|value| value.checked_mul(size_of::<i32>()))
        .and_then(|value| value.checked_mul(utf8_columns))
        .ok_or(ColumnarError::SizeOverflow)?;
    let values = rows
        .checked_mul(size_of::<i64>())
        .and_then(|value| value.checked_mul(i64_columns))
        .ok_or(ColumnarError::SizeOverflow)?;
    validity
        .checked_mul(utf8_columns + i64_columns)
        .and_then(|value| value.checked_add(offsets))
        .and_then(|value| value.checked_add(text_bytes))
        .and_then(|value| value.checked_add(values))
        .ok_or(ColumnarError::SizeOverflow)
}

/// Builds identifier, vector and status columns. A row without a vector is stored as zeros.
/// `status_bytes` is the space reserved for the status text.
pub(crate) fn build_embedding_batch<'a>(
    schema: &Schema,
    dimension: u32,
    rows: impl ExactSizeIterator<
            Item = Result<(&'a str, Option<&'a [f32]>, EmbeddingStatus), ColumnarError>,
        > + Clone,
    status_bytes: usize,
    failure: ColumnarError,
) -> Result<RecordBatch, ColumnarError> {
    let row_count = rows.len();
    let list_length = i32::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?;
    let dimension = usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?;
    let component_count = row_count
        .checked_mul(dimension)
        .ok_or(ColumnarError::SizeOverflow)?;
    let identifier_bytes = rows.clone().try_fold(0_usize, |total, row| {
        total
            .checked_add(row?.0.len())
            .ok_or(ColumnarError::SizeOverflow)
    })?;
    let list_field = match schema.field(1).data_type() {
        DataType::FixedSizeList(field, length) if *length == list_length => Arc::clone(field),
        _ => return Err(failure),
    };
    let mut identifiers = StringBuilder::with_capacity(row_count, identifier_bytes);
    let mut vectors = FixedSizeListBuilder::with_capacity(
        Float32Builder::with_capacity(component_count),
        list_length,
        row_count,
    )
    .with_field(list_field);
    let mut statuses = StringBuilder::with_capacity(row_count, status_bytes);
    for row in rows {
        let (identifier, vector, status) = row?;
        identifiers.append_value(identifier);
        match vector {
            Some(vector) => vectors.values().append_slice(vector),
            None => vectors.values().append_value_n(0.0, dimension),
        }
        vectors.append(true);
        statuses.append_value(status.wire_name());
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(identifiers.finish()),
        Arc::new(vectors.finish()),
        Arc::new(statuses.finish()),
    ];
    RecordBatch::try_new(Arc::new(schema.clone()), columns).map_err(|_| failure)
}

pub(crate) fn build_record_batch<R: LogicalRow>(
    schema: &Schema,
    rows: &[R],
    writer_error: ColumnarError,
) -> Result<RecordBatch, ColumnarError> {
    let columns = R::COLUMNS
        .iter()
        .map(|column| -> Result<ArrayRef, ColumnarError> {
            Ok(match column.values {
                ColumnValues::Utf8(get) => {
                    let mut values =
                        StringBuilder::with_capacity(rows.len(), text_bytes(rows, get)?);
                    for row in rows {
                        values.append_value(get(row));
                    }
                    Arc::new(values.finish())
                }
                ColumnValues::UInt64(get) => {
                    let mut values = UInt64Builder::with_capacity(rows.len());
                    for row in rows {
                        values.append_value(get(row));
                    }
                    Arc::new(values.finish())
                }
                ColumnValues::Int64(get) => {
                    let mut values = Int64Builder::with_capacity(rows.len());
                    for row in rows {
                        values.append_value(get(row));
                    }
                    Arc::new(values.finish())
                }
                // Null rows still occupy a zero-filled value slot.
                ColumnValues::OptionalUInt64(get) => {
                    let mut values = UInt64Builder::with_capacity(rows.len());
                    for row in rows {
                        values.append_option(get(row));
                    }
                    Arc::new(values.finish())
                }
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    RecordBatch::try_new(Arc::new(schema.clone()), columns).map_err(|_| writer_error)
}

pub(crate) struct StockRow<'a, R> {
    batch: &'a RecordBatch,
    local: usize,
    profile: PhantomData<fn(&R)>,
}

impl<'a, R: LogicalRow> StockRow<'a, R> {
    pub(crate) fn text(&self, column: usize) -> Option<&'a str> {
        let batch: &'a RecordBatch = self.batch;
        let values = batch.columns().get(column)?;
        Some(
            values
                .as_any()
                .downcast_ref::<StringArray>()?
                .value(self.local),
        )
    }

    pub(crate) fn unsigned(&self, column: usize) -> Option<u64> {
        let values = self.batch.columns().get(column)?;
        Some(
            values
                .as_any()
                .downcast_ref::<UInt64Array>()?
                .value(self.local),
        )
    }

    pub(crate) fn optional(&self, column: usize) -> Option<Option<u64>> {
        let values = self.batch.columns().get(column)?;
        let values = values.as_any().downcast_ref::<UInt64Array>()?;
        Some((!values.is_null(self.local)).then(|| values.value(self.local)))
    }

    pub(crate) fn signed(&self, column: usize) -> Option<i64> {
        let values = self.batch.columns().get(column)?;
        Some(
            values
                .as_any()
                .downcast_ref::<Int64Array>()?
                .value(self.local),
        )
    }

    pub(crate) fn matches(&self, expected: &R) -> bool {
        R::COLUMNS
            .iter()
            .enumerate()
            .all(|(index, column)| match column.values {
                ColumnValues::Utf8(get) => self.text(index) == Some(get(expected)),
                ColumnValues::UInt64(get) => self.unsigned(index) == Some(get(expected)),
                ColumnValues::Int64(get) => self.signed(index) == Some(get(expected)),
                ColumnValues::OptionalUInt64(get) => self.optional(index) == Some(get(expected)),
            })
    }
}

pub(crate) fn visit_stock_batch<R: LogicalRow>(
    batch: &RecordBatch,
    stock_decode: ColumnarError,
    global_row: &mut usize,
    mut visit: impl FnMut(usize, &StockRow<'_, R>) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    validate_stock_columns(batch, R::COLUMNS.len(), stock_decode)?;
    for (column, values) in R::COLUMNS.iter().zip(batch.columns()) {
        let typed = match column.values {
            ColumnValues::Utf8(_) => values.as_any().is::<StringArray>(),
            ColumnValues::UInt64(_) | ColumnValues::OptionalUInt64(_) => {
                values.as_any().is::<UInt64Array>()
            }
            ColumnValues::Int64(_) => values.as_any().is::<Int64Array>(),
        };
        if !typed {
            return Err(stock_decode);
        }
    }
    if R::COLUMNS
        .iter()
        .zip(batch.columns())
        .any(|(column, values)| !column.nullable() && values.null_count() != 0)
    {
        return Err(stock_decode);
    }
    for local in 0..batch.num_rows() {
        visit(
            *global_row,
            &StockRow {
                batch,
                local,
                profile: PhantomData,
            },
        )?;
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}

pub(crate) fn validate_stock_columns(
    batch: &RecordBatch,
    columns: usize,
    stock_decode: ColumnarError,
) -> Result<(), ColumnarError> {
    if batch.num_columns() != columns {
        return Err(stock_decode);
    }
    for column in batch.columns() {
        column.to_data().validate_full().map_err(|_| stock_decode)?;
    }
    Ok(())
}

pub(crate) fn validate_metadata_entries<'a>(
    entries: impl ExactSizeIterator<Item = (Option<&'a str>, Option<&'a str>)>,
    expected: &[(String, String)],
    maximum_bytes: usize,
    failure: ColumnarError,
) -> Result<(), ColumnarError> {
    if entries.len() != expected.len() {
        return Err(failure);
    }
    let mut total = 0_usize;
    for ((key, value), (expected_key, expected_value)) in entries.zip(expected) {
        let key = key.ok_or(failure)?;
        let value = value.ok_or(failure)?;
        total = total
            .checked_add(key.len())
            .and_then(|sum| sum.checked_add(value.len()))
            .ok_or(ColumnarError::SizeOverflow)?;
        if key != expected_key || value != expected_value || value.is_empty() {
            return Err(failure);
        }
    }
    if total > maximum_bytes {
        return Err(failure);
    }
    Ok(())
}
