use arrow::{
    array::{Array, FixedSizeListArray, Float32Array, StringArray},
    record_batch::RecordBatch,
};
use marklab_data::CellId;

use super::{logical::validate_stock_columns, ColumnarError};
use crate::{CellEmbeddingRowLink, EmbeddingError, EmbeddingStatus, ExpectedCellSet};

pub(crate) fn typed_column<T: 'static>(
    batch: &RecordBatch,
    index: usize,
    failure: ColumnarError,
) -> Result<&T, ColumnarError> {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<T>()
        .ok_or(failure)
}

/// Decoded embedding batch: identifiers, fixed-size vectors and statuses, none of them null.
pub(crate) struct EmbeddingBatch<'a> {
    pub(crate) ids: &'a StringArray,
    pub(crate) statuses: &'a StringArray,
    vectors: &'a FixedSizeListArray,
    components: &'a Float32Array,
    dimension: usize,
}

impl<'a> EmbeddingBatch<'a> {
    pub(crate) fn new(
        batch: &'a RecordBatch,
        dimension: u32,
        stock_decode: ColumnarError,
    ) -> Result<Self, ColumnarError> {
        validate_stock_columns(batch, 3, stock_decode)?;
        let ids = typed_column::<StringArray>(batch, 0, stock_decode)?;
        let vectors = typed_column::<FixedSizeListArray>(batch, 1, stock_decode)?;
        let components = vectors
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or(stock_decode)?;
        let statuses = typed_column::<StringArray>(batch, 2, stock_decode)?;
        if ids.null_count() != 0
            || vectors.null_count() != 0
            || components.null_count() != 0
            || statuses.null_count() != 0
            || vectors.value_length()
                != i32::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?
        {
            return Err(stock_decode);
        }
        Ok(Self {
            ids,
            statuses,
            vectors,
            components,
            dimension: usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?,
        })
    }

    pub(crate) fn vector(&self, row: usize) -> Result<Option<&'a [f32]>, ColumnarError> {
        let start = self.vectors.value_offset_at(row);
        let end = start
            .checked_add(self.dimension)
            .ok_or(ColumnarError::SizeOverflow)?;
        Ok(self.components.values().get(start..end))
    }
}

pub(crate) fn is_canonical_vector(status: EmbeddingStatus, vector: &[f32]) -> bool {
    vector.iter().all(|value| {
        value.is_finite()
            && (*value != 0.0 || value.to_bits() == 0)
            && (status == EmbeddingStatus::Present || value.to_bits() == 0)
    })
}

#[derive(Clone, Copy)]
pub(crate) struct CellBatchFailures {
    pub(crate) stock_decode: ColumnarError,
    pub(crate) cell_order: ColumnarError,
    pub(crate) status: ColumnarError,
    pub(crate) component: ColumnarError,
}

impl CellBatchFailures {
    pub(crate) fn table_construction(self, error: EmbeddingError) -> ColumnarError {
        match error {
            EmbeddingError::SizeOverflow => ColumnarError::SizeOverflow,
            EmbeddingError::RetainedByteBudgetExceeded { required, maximum } => {
                ColumnarError::RetainedByteBudgetExceeded { required, maximum }
            }
            EmbeddingError::AllocationFailed { requested } => {
                ColumnarError::AllocationFailed { requested }
            }
            _ => self.component,
        }
    }
}

pub(crate) fn visit_cell_embedding_batch<F>(
    batch: &RecordBatch,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    dimension: u32,
    failures: CellBatchFailures,
    global_row: &mut usize,
    visit: &mut F,
) -> Result<(), ColumnarError>
where
    F: FnMut(&CellId, EmbeddingStatus, &[f32]) -> Result<(), ColumnarError>,
{
    let rows = EmbeddingBatch::new(batch, dimension, failures.stock_decode)?;
    for local_row in 0..batch.num_rows() {
        let expected_cell = expected
            .cells()
            .get(*global_row)
            .ok_or(failures.cell_order)?;
        let link = row_link
            .entries()
            .get(*global_row)
            .ok_or(failures.cell_order)?;
        if rows.ids.value(local_row) != expected_cell.as_str() || link.cell_id() != expected_cell {
            return Err(failures.cell_order);
        }
        let status = EmbeddingStatus::from_wire_name(rows.statuses.value(local_row))
            .ok_or(failures.status)?;
        if status != link.status() {
            return Err(failures.status);
        }
        let vector = rows.vector(local_row)?.ok_or(failures.stock_decode)?;
        if !is_canonical_vector(status, vector) {
            return Err(failures.component);
        }
        visit(expected_cell, status, vector)?;
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}
