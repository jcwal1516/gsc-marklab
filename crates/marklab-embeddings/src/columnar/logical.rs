//! One logical column profile per table kind, shared by the Arrow IPC and Parquet encodings.
//!
//! A table kind declares its columns once, each as a name, a key role and a typed accessor into
//! its canonical row. Both encodings derive their Arrow schema, table manifest, record batches,
//! decoded-byte charges and stock-decoder comparison from that declaration. Framing, pages,
//! levels, row groups and the physical preflight of a hostile file stay in each format.

use std::{marker::PhantomData, mem::size_of, sync::Arc};

use arrow::{
    array::{
        Array, ArrayRef, Int64Array, Int64Builder, StringArray, StringBuilder, UInt64Array,
        UInt64Builder,
    },
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use marklab_project::{TableColumn, TableColumnType, TableManifestError, TableScalarType};

use super::ColumnarError;

/// Whether a column belongs to the table's primary key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ColumnRole {
    /// Part of the primary key, in column order.
    Key,
    /// A non-key value.
    Value,
}

/// The type of one canonical column and the accessor that reads it from a row.
pub(crate) enum ColumnValues<R> {
    /// Required UTF-8 text.
    Utf8(fn(&R) -> &str),
    /// Required unsigned 64-bit integer.
    UInt64(fn(&R) -> u64),
    /// Required signed 64-bit integer.
    Int64(fn(&R) -> i64),
    /// Unsigned 64-bit integer that each row may leave null.
    OptionalUInt64(fn(&R) -> Option<u64>),
}

impl<R> Clone for ColumnValues<R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R> Copy for ColumnValues<R> {}

/// One canonical column.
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

    /// Whether a row may leave this column null.
    pub(crate) const fn nullable(&self) -> bool {
        matches!(self.values, ColumnValues::OptionalUInt64(_))
    }
}

/// A canonical row whose table has one fixed, flat column profile.
pub(crate) trait LogicalRow: Sized + 'static {
    /// Columns in physical order.
    const COLUMNS: &'static [LogicalColumn<Self>];
}

/// Arrow fields of the canonical schema; the Parquet writer encodes the same Arrow schema.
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

/// Table-manifest columns and primary key of the canonical schema.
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

/// UTF-8 bytes of one text column across `rows`.
pub(crate) fn text_bytes<R>(rows: &[R], get: fn(&R) -> &str) -> Result<usize, ColumnarError> {
    rows.iter().try_fold(0_usize, |total, row| {
        total
            .checked_add(get(row).len())
            .ok_or(ColumnarError::SizeOverflow)
    })
}

/// Decoded Arrow bytes of one block of rows: validity per column, offsets and text per UTF-8
/// column, and eight bytes per integer value.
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

/// Decoded bytes summed over consecutive blocks of `block_rows` rows.
pub(crate) fn aggregate_decoded_bytes<R: LogicalRow>(
    rows: &[R],
    block_rows: usize,
) -> Result<u64, ColumnarError> {
    sum_blocks(rows, block_rows, decoded_bytes)
}

/// `bytes` summed over consecutive blocks of `block_rows` rows.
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

/// Build one canonical record batch; `writer_error` is the encoding's writer failure.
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
                // A null row stores zero; Arrow IPC writes no bitmap for a batch without nulls.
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

/// One row of a stock-decoded record batch whose columns match the profile of `R`.
pub(crate) struct StockRow<'a, R> {
    batch: &'a RecordBatch,
    local: usize,
    profile: PhantomData<fn(&R)>,
}

impl<'a, R: LogicalRow> StockRow<'a, R> {
    /// Text of a UTF-8 column, or `None` for another column.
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

    /// Value of an unsigned 64-bit column, or `None` for another column.
    pub(crate) fn unsigned(&self, column: usize) -> Option<u64> {
        let values = self.batch.columns().get(column)?;
        Some(
            values
                .as_any()
                .downcast_ref::<UInt64Array>()?
                .value(self.local),
        )
    }

    /// Value of a nullable unsigned 64-bit column, or `None` for another column.
    pub(crate) fn optional(&self, column: usize) -> Option<Option<u64>> {
        let values = self.batch.columns().get(column)?;
        let values = values.as_any().downcast_ref::<UInt64Array>()?;
        Some((!values.is_null(self.local)).then(|| values.value(self.local)))
    }

    /// Value of a signed 64-bit column, or `None` for another column.
    pub(crate) fn signed(&self, column: usize) -> Option<i64> {
        let values = self.batch.columns().get(column)?;
        Some(
            values
                .as_any()
                .downcast_ref::<Int64Array>()?
                .value(self.local),
        )
    }

    /// Whether every cell equals the corresponding cell of the canonical row.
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

/// Validate one stock-decoded batch against the profile of `R`, then visit each row with its
/// global row index. `stock_decode` is the encoding's stock-decoder failure.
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

/// Require a stock-decoded batch to have `columns` columns whose arrays are fully valid.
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

/// Require application metadata to equal the canonical entries, in order, within a byte limit.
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
