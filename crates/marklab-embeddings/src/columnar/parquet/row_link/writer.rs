use std::io::Write;

use crate::CellEmbeddingRowLink;

use super::super::super::{
    arrow::physical::validity_bytes, enforce_decoded_budget, ColumnarError,
    EmbeddingColumnarBudgets, RowLinkColumnarWriteSummary,
};
use super::{
    super::{
        columns::{write_rows, writer_estimates},
        memory::enforce_footer_bound,
        profile::MAXIMUM_ROWS,
    },
    profile::{row_link_schema, writer_properties},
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
    enforce_decoded_budget(estimate_decoded_bytes(row_link)?, budgets)?;
    enforce_footer_bound(row_link.entries().len())?;
    writer_estimates(row_link.entries())?.enforce_working_memory(budgets)?;

    let written = write_rows(
        output,
        row_link_schema(),
        writer_properties(row_link),
        row_link.entries(),
        budgets,
    )?;
    Ok(RowLinkColumnarWriteSummary::new(
        written.content_digest(),
        written.encoded_byte_len(),
        row_link.row_count(),
    ))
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
