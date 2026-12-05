use super::{levels::validate_plain_cell_ids, *};
use crate::columnar::parquet::{
    columns::{validate_page_sequence, validate_presence},
    physical::{validate_fixed_width, validate_strings},
};

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_pages(
    bytes: &[u8],
    base_offset: usize,
    start: usize,
    end: usize,
    column_index: usize,
    group_start_row: usize,
    group_rows: usize,
    row_link: &CellEmbeddingRowLink,
) -> Result<usize, ColumnarError> {
    validate_pages_profile(
        bytes,
        base_offset,
        start,
        end,
        column_index,
        group_start_row,
        group_rows,
        Some(row_link),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::columnar::parquet) fn validate_pages_profile(
    bytes: &[u8],
    base_offset: usize,
    start: usize,
    end: usize,
    column_index: usize,
    group_start_row: usize,
    group_rows: usize,
    row_link: Option<&CellEmbeddingRowLink>,
    statuses: Option<&[crate::EmbeddingStatus]>,
) -> Result<usize, ColumnarError> {
    validate_page_sequence(
        bytes,
        base_offset,
        start,
        end,
        group_rows,
        ParquetFailure::InvalidPageHeader,
        |physical, page_start_row| {
            let page = physical
                .header
                .data_page_header_v2
                .as_ref()
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?;
            let rows = usize::try_from(page.num_rows)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let values = usize::try_from(page.num_values)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let nulls = usize::try_from(page.num_nulls)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let definitions = usize::try_from(page.definition_levels_byte_length)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            let repetitions = usize::try_from(page.repetition_levels_byte_length)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidPage))?;
            if rows == 0
                || values != rows
                || page_start_row
                    .checked_add(rows)
                    .is_none_or(|value| value > group_rows)
                || repetitions != 0
                || (column_index < 2 && (definitions != 0 || nulls != 0))
                || (column_index == 2 && definitions == 0)
            {
                return Err(parquet_failure(ParquetFailure::InvalidPage));
            }
            let body = physical.body;
            let data = body
                .get(definitions..)
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?;
            match column_index {
                0 => {
                    let absolute_start = group_start_row
                        .checked_add(page_start_row)
                        .ok_or(ColumnarError::SizeOverflow)?;
                    if let Some(row_link) = row_link {
                        validate_plain_cell_ids(data, row_link, absolute_start, rows)?;
                    } else {
                        validate_strings(data, rows)?;
                    }
                }
                1 => validate_fixed_width(data, values, size_of::<u64>())?,
                // Without a canonical link, a cell has an embedding row when its status says so.
                2 => {
                    let absolute_start = group_start_row
                        .checked_add(page_start_row)
                        .ok_or(ColumnarError::SizeOverflow)?;
                    validate_presence(
                        body.get(..definitions)
                            .ok_or_else(|| parquet_failure(ParquetFailure::InvalidPage))?,
                        rows,
                        nulls,
                        |index| {
                            let absolute = absolute_start.checked_add(index)?;
                            match row_link {
                                Some(link) => Some(
                                    link.entries()
                                        .get(absolute)?
                                        .source_embedding_row()
                                        .is_some(),
                                ),
                                None => Some(matches!(
                                    statuses?.get(absolute)?,
                                    crate::EmbeddingStatus::Present
                                        | crate::EmbeddingStatus::QcRejected
                                )),
                            }
                        },
                    )?;
                    validate_fixed_width(data, values - nulls, size_of::<u64>())?;
                }
                _ => return Err(parquet_failure(ParquetFailure::InvalidPage)),
            }
            Ok(rows)
        },
    )
}
