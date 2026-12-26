use marklab_parquet::RowGroupMetaData;

use super::{
    super::{physical::validated_group_range, preflight::PreparedCellEmbeddingParquet},
    record::parquet_failure,
};
use crate::columnar::{ColumnarError, ParquetFailure};

pub(super) fn estimate_maximum_group_peak(
    prepared: &PreparedCellEmbeddingParquet,
    dimension: u32,
) -> Result<usize, ColumnarError> {
    prepared
        .metadata
        .row_groups()
        .iter()
        .try_fold(0_usize, |maximum, group| {
            estimate_group_peak(group, dimension).map(|required| maximum.max(required))
        })
}

pub(super) fn estimate_group_peak(
    row_group: &RowGroupMetaData,
    dimension: u32,
) -> Result<usize, ColumnarError> {
    let (_, encoded_bytes) = validated_group_range(row_group, 3)?;
    let rows = usize::try_from(row_group.num_rows())
        .map_err(|_| parquet_failure(ParquetFailure::StockDecode))?;
    let components = rows
        .checked_mul(usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?)
        .ok_or(ColumnarError::SizeOverflow)?;
    let arrow_output = components
        .checked_mul(size_of::<f32>())
        .and_then(|value| value.checked_add(encoded_bytes))
        .and_then(|value| {
            value.checked_add(
                rows.checked_add(1)?
                    .checked_mul(size_of::<i32>())?
                    .checked_mul(2)?,
            )
        })
        .ok_or(ColumnarError::SizeOverflow)?;
    encoded_bytes
        .checked_mul(2)
        .and_then(|value| value.checked_add(arrow_output.checked_mul(2)?))
        .and_then(|value| value.checked_add(components.checked_mul(4)?))
        .ok_or(ColumnarError::SizeOverflow)
}
