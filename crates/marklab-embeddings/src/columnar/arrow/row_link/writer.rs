use std::io::Write;

use crate::{
    columnar::{
        arrow::{
            columns::buffer_count,
            physical::{enforce_writer_budgets, write_record_batches},
        },
        logical::{aggregate_decoded_bytes, build_record_batch},
    },
    CellEmbeddingRowLink, CellEmbeddingRowLinkEntry,
};

use super::{
    super::{
        super::super::{ColumnarError, EmbeddingColumnarBudgets, RowLinkColumnarWriteSummary},
        profile::{
            enforce_decoded_budget, validity_bytes, ALIGNMENT, MAXIMUM_MESSAGE_BYTES,
            RECORD_BATCH_ROWS,
        },
    },
    profile::row_link_schema,
};

/// Write the exact deterministic Arrow IPC profile for a canonical row link.
pub fn write_cell_embedding_row_link_arrow(
    output: &mut dyn Write,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<RowLinkColumnarWriteSummary, ColumnarError> {
    let row_count = row_link.entries().len();
    let decoded_bytes = aggregate_decoded_bytes(row_link.entries(), RECORD_BATCH_ROWS)?;
    enforce_decoded_budget(decoded_bytes, budgets)?;
    let maximum_batch_bytes = estimate_batch_bytes(row_link)?;
    enforce_writer_budgets(row_count, decoded_bytes, maximum_batch_bytes, budgets)?;
    let schema = row_link_schema(row_link)?;
    let encoded =
        write_record_batches(output, &schema, row_count, budgets, |schema, start, end| {
            let rows = row_link
                .entries()
                .get(start..end)
                .ok_or(ColumnarError::SizeOverflow)?;
            build_record_batch(schema, rows, ColumnarError::ArrowWriter)
        })?;
    Ok(RowLinkColumnarWriteSummary::new(
        encoded.content_digest,
        encoded.encoded_byte_len,
        row_link.row_count(),
    ))
}

fn estimate_batch_bytes(row_link: &CellEmbeddingRowLink) -> Result<usize, ColumnarError> {
    let rows = row_link.entries().len().min(RECORD_BATCH_ROWS);
    let identifier_bytes = row_link
        .entries()
        .chunks(RECORD_BATCH_ROWS)
        .map(|batch| {
            batch.iter().try_fold(0_usize, |total, entry| {
                total
                    .checked_add(entry.cell_id().as_str().len())
                    .ok_or(ColumnarError::SizeOverflow)
            })
        })
        .try_fold(0_usize, |maximum, bytes| {
            bytes.map(|bytes| maximum.max(bytes))
        })?;
    let offsets = rows
        .checked_add(1)
        .and_then(|value| value.checked_mul(size_of::<i32>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let values = rows
        .checked_mul(2)
        .and_then(|value| value.checked_mul(size_of::<u64>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let validity = validity_bytes(rows)?
        .checked_mul(3)
        .ok_or(ColumnarError::SizeOverflow)?;
    identifier_bytes
        .checked_add(offsets)
        .and_then(|value| value.checked_add(values))
        .and_then(|value| value.checked_add(validity))
        .and_then(|value| {
            value.checked_add(buffer_count::<CellEmbeddingRowLinkEntry>() * (ALIGNMENT - 1))
        })
        .and_then(|value| value.checked_add(MAXIMUM_MESSAGE_BYTES))
        .ok_or(ColumnarError::SizeOverflow)
}
