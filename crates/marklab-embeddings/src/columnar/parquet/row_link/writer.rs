use std::io::Write;

use crate::{columnar::logical::LogicalRow, CellEmbeddingRowLink, CellEmbeddingRowLinkEntry};

use super::super::super::{
    arrow::physical::validity_bytes, enforce_decoded_budget, enforce_retained_budget,
    enforce_row_group_budget, ColumnarError, EmbeddingColumnarBudgets, RowLinkColumnarWriteSummary,
};
use super::{
    super::{
        columns::write_rows,
        profile::{MAXIMUM_FOOTER_BYTES, MAXIMUM_ROWS, PUBLIC_BATCH_ROWS, ROW_GROUP_ROWS},
        writer::{
            estimate_metadata_retained_bytes_for_columns, MAXIMUM_ENCODED_FOOTER_BASE_BYTES,
            MAXIMUM_ENCODED_FOOTER_BYTES_PER_ROW_GROUP, WRITER_FIXED_RETAINED_BYTES,
        },
    },
    profile::{row_link_schema, writer_properties, ROOT_NAME},
};

/// Write the exact deterministic Parquet profile for a canonical row link.
///
/// The retained-byte budget excludes buffering owned by the caller-provided output sink.
pub fn write_cell_embedding_row_link_parquet(
    output: &mut (dyn Write + Send),
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<RowLinkColumnarWriteSummary, ColumnarError> {
    if row_link.entries().len() > MAXIMUM_ROWS {
        return Err(ColumnarError::ParquetWriter);
    }
    let decoded_bytes = estimate_decoded_bytes(row_link)?;
    enforce_decoded_budget(decoded_bytes, budgets)?;
    let estimates = estimate_writer_memory(row_link)?;
    enforce_row_group_budget(estimates.row_group_bytes, budgets)?;
    enforce_retained_budget(estimates.retained_bytes, budgets)?;

    let written = write_rows(
        output,
        row_link_schema(),
        writer_properties(row_link),
        ROOT_NAME,
        row_link.entries(),
        budgets,
    )?;
    Ok(RowLinkColumnarWriteSummary::new(
        written.content_digest(),
        written.encoded_byte_len(),
        row_link.row_count(),
    ))
}

#[derive(Clone, Copy)]
struct WriterMemoryEstimate {
    row_group_bytes: usize,
    retained_bytes: usize,
}

fn estimate_writer_memory(
    row_link: &CellEmbeddingRowLink,
) -> Result<WriterMemoryEstimate, ColumnarError> {
    let row_count = row_link.entries().len();
    let row_group_count = row_count.div_ceil(ROW_GROUP_ROWS);
    let encoded_footer_bytes = MAXIMUM_ENCODED_FOOTER_BASE_BYTES
        .checked_add(
            row_group_count
                .checked_mul(MAXIMUM_ENCODED_FOOTER_BYTES_PER_ROW_GROUP)
                .ok_or(ColumnarError::SizeOverflow)?,
        )
        .ok_or(ColumnarError::SizeOverflow)?;
    if encoded_footer_bytes > MAXIMUM_FOOTER_BYTES {
        return Err(ColumnarError::ParquetWriter);
    }
    let group_rows = row_count.min(ROW_GROUP_ROWS);
    let batch_rows = row_count.min(PUBLIC_BATCH_ROWS);
    let group_identifiers = maximum_identifier_bytes(row_link, ROW_GROUP_ROWS)?;
    let batch_identifiers = maximum_identifier_bytes(row_link, PUBLIC_BATCH_ROWS)?;
    let uncompressed_values = group_rows
        .checked_mul(size_of::<i32>())
        .and_then(|value| value.checked_add(group_identifiers))
        .and_then(|value| value.checked_add(group_rows.checked_mul(size_of::<u64>())?))
        .and_then(|value| value.checked_add(group_rows.checked_mul(size_of::<u64>())?))
        .ok_or(ColumnarError::SizeOverflow)?;
    let level_bytes = validity_bytes(group_rows)?
        .checked_mul(2)
        .ok_or(ColumnarError::SizeOverflow)?;
    let columns = CellEmbeddingRowLinkEntry::COLUMNS.len();
    let pages = group_rows
        .checked_mul(columns)
        .ok_or(ColumnarError::SizeOverflow)?;
    let page_overhead = pages
        .checked_mul(1024 + 4 * size_of::<bytes::Bytes>())
        .ok_or(ColumnarError::SizeOverflow)?;
    let row_group_bytes = uncompressed_values
        .checked_add(level_bytes)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(page_overhead))
        .ok_or(ColumnarError::SizeOverflow)?;
    let input_batch = batch_rows
        .checked_mul(size_of::<u64>())
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(batch_identifiers))
        .and_then(|value| value.checked_add(batch_rows.checked_mul(size_of::<i32>())?))
        .and_then(|value| value.checked_add(validity_bytes(batch_rows).ok()?))
        .ok_or(ColumnarError::SizeOverflow)?;
    let level_workspaces = batch_rows
        .checked_mul(16)
        .ok_or(ColumnarError::SizeOverflow)?;
    let page_transient = uncompressed_values
        .checked_add(level_bytes)
        .and_then(|value| value.checked_mul(4))
        .ok_or(ColumnarError::SizeOverflow)?;
    let metadata = estimate_metadata_retained_bytes_for_columns(row_group_count, columns)?;
    let row_group_local_peak = input_batch
        .checked_add(level_workspaces)
        .and_then(|value| value.checked_add(row_group_bytes))
        .and_then(|value| value.checked_add(page_transient))
        .and_then(|value| value.checked_add(WRITER_FIXED_RETAINED_BYTES))
        .ok_or(ColumnarError::SizeOverflow)?;
    let retained_bytes = row_group_local_peak
        .checked_add(metadata)
        .ok_or(ColumnarError::SizeOverflow)?;
    Ok(WriterMemoryEstimate {
        row_group_bytes: row_group_local_peak,
        retained_bytes,
    })
}

fn maximum_identifier_bytes(
    row_link: &CellEmbeddingRowLink,
    chunk_rows: usize,
) -> Result<usize, ColumnarError> {
    let mut maximum = 0_usize;
    let mut current = 0_usize;
    for (index, entry) in row_link.entries().iter().enumerate() {
        if index != 0 && index % chunk_rows == 0 {
            maximum = maximum.max(current);
            current = 0;
        }
        current = current
            .checked_add(entry.cell_id().as_str().len())
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(maximum.max(current))
}

pub(super) fn estimate_decoded_bytes(
    row_link: &CellEmbeddingRowLink,
) -> Result<u64, ColumnarError> {
    let row_count = row_link.entries().len();
    let identifiers = row_link.entries().iter().try_fold(0_u64, |total, entry| {
        total
            .checked_add(
                u64::try_from(entry.cell_id().as_str().len())
                    .map_err(|_| ColumnarError::SizeOverflow)?,
            )
            .ok_or(ColumnarError::SizeOverflow)
    })?;
    let fixed = row_count
        .checked_mul(size_of::<u64>() * 2)
        .and_then(|value| value.checked_add((row_count + 1).checked_mul(size_of::<i32>())?))
        .and_then(|value| value.checked_add(validity_bytes(row_count).ok()?))
        .ok_or(ColumnarError::SizeOverflow)?;
    identifiers
        .checked_add(u64::try_from(fixed).map_err(|_| ColumnarError::SizeOverflow)?)
        .ok_or(ColumnarError::SizeOverflow)
}
