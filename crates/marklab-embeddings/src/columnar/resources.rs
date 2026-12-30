use std::mem::size_of;

use crate::{EmbeddingStatus, ExpectedCellSet};

use super::{arrow::physical::validity_bytes, ColumnarError};

pub(crate) fn estimate_materialized_table_bytes(
    expected: &ExpectedCellSet,
    dimension: u32,
) -> Result<usize, ColumnarError> {
    let component_bytes = expected
        .cells()
        .len()
        .checked_mul(usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?)
        .and_then(|value| value.checked_mul(size_of::<f32>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let row_bytes = expected
        .cells()
        .len()
        .checked_mul(size_of::<marklab_data::CellId>() + size_of::<EmbeddingStatus>())
        .ok_or(ColumnarError::SizeOverflow)?;
    let identifier_bytes = expected.cells().iter().try_fold(0_usize, |total, cell| {
        total
            .checked_add(cell.as_str().len())
            .ok_or(ColumnarError::SizeOverflow)
    })?;
    component_bytes
        .checked_add(row_bytes)
        .and_then(|value| value.checked_add(identifier_bytes))
        .ok_or(ColumnarError::SizeOverflow)
}

/// Bytes of the decoded columns when `batch_rows` rows are decoded at a time.
pub(crate) fn embedding_decoded_bytes(
    row_count: usize,
    dimension: u32,
    identifier_bytes: usize,
    status_bytes: usize,
    batch_rows: usize,
) -> Result<u64, ColumnarError> {
    let dimension = usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?;
    let mut required = 0_usize;
    let mut start = 0_usize;
    while start < row_count {
        let rows = row_count
            .checked_sub(start)
            .ok_or(ColumnarError::SizeOverflow)?
            .min(batch_rows);
        let components = rows
            .checked_mul(dimension)
            .ok_or(ColumnarError::SizeOverflow)?;
        let offsets = rows
            .checked_add(1)
            .and_then(|value| value.checked_mul(size_of::<i32>()))
            .and_then(|value| value.checked_mul(2))
            .ok_or(ColumnarError::SizeOverflow)?;
        let validity = validity_bytes(rows)?
            .checked_mul(3)
            .and_then(|value| value.checked_add(validity_bytes(components).ok()?))
            .ok_or(ColumnarError::SizeOverflow)?;
        required = required
            .checked_add(
                components
                    .checked_mul(size_of::<f32>())
                    .and_then(|value| value.checked_add(offsets))
                    .and_then(|value| value.checked_add(validity))
                    .ok_or(ColumnarError::SizeOverflow)?,
            )
            .ok_or(ColumnarError::SizeOverflow)?;
        start = start.checked_add(rows).ok_or(ColumnarError::SizeOverflow)?;
    }
    required = required
        .checked_add(identifier_bytes)
        .and_then(|value| value.checked_add(status_bytes))
        .ok_or(ColumnarError::SizeOverflow)?;
    u64::try_from(required).map_err(|_| ColumnarError::SizeOverflow)
}
