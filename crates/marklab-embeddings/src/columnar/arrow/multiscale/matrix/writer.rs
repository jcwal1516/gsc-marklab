use crate::columnar::arrow::multiscale::writer::enforce_footer_bound;
use std::io::Write;

use crate::{PatchEmbeddingTable, RegionEmbeddingTable, SlideEmbeddingTable};

use super::super::super::physical::{enforce_writer_budgets, write_record_batches};
use super::profile::{schema, BUFFER_COUNT};
use crate::columnar::arrow::profile::{ALIGNMENT, MAXIMUM_MESSAGE_BYTES, RECORD_BATCH_ROWS};
use crate::columnar::{
    multiscale::{
        build_matrix_batch, matrix_decoded_bytes, validate_matrix_domain, MultiscaleMatrixTable,
    },
    ColumnarError, ColumnarWriteSummary, EmbeddingColumnarBudgets,
};

macro_rules! typed_writer {
    ($name:ident, $table:ty) => {
        #[doc = "Write one exact deterministic multiscale Arrow matrix profile."]
        pub fn $name(
            output: &mut dyn Write,
            table: &$table,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<ColumnarWriteSummary, ColumnarError> {
            write_matrix_arrow(output, table, budgets)
        }
    };
}

typed_writer!(write_patch_embedding_table_arrow, PatchEmbeddingTable);
typed_writer!(write_region_embedding_table_arrow, RegionEmbeddingTable);
typed_writer!(write_slide_embedding_table_arrow, SlideEmbeddingTable);

fn write_matrix_arrow(
    output: &mut dyn Write,
    table: &dyn MultiscaleMatrixTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ColumnarWriteSummary, ColumnarError> {
    validate_matrix_domain(table)?;
    let row_count = table.row_count();
    enforce_footer_bound(row_count)?;
    let estimates = estimates(table)?;
    enforce_writer_budgets(
        row_count,
        estimates.decoded,
        estimates.maximum_batch,
        budgets,
    )?;
    let schema = schema(table)?;
    let encoded =
        write_record_batches(output, &schema, row_count, budgets, |schema, start, end| {
            build_matrix_batch(schema, table, start, end, ColumnarError::ArrowWriter)
        })?;
    Ok(ColumnarWriteSummary::new(
        encoded.content_digest,
        encoded.encoded_byte_len,
        encoded.row_count,
        table.dimension(),
    ))
}

#[derive(Clone, Copy)]
struct Estimates {
    decoded: u64,
    maximum_batch: usize,
}

fn estimates(table: &dyn MultiscaleMatrixTable) -> Result<Estimates, ColumnarError> {
    let mut decoded = 0_u64;
    let mut maximum_batch = 0_usize;
    let mut start = 0_usize;
    while start < table.row_count() {
        let end = start
            .checked_add(RECORD_BATCH_ROWS)
            .map(|value| value.min(table.row_count()))
            .ok_or(ColumnarError::SizeOverflow)?;
        let bytes = matrix_decoded_bytes(table, start, end)?;
        decoded = decoded
            .checked_add(u64::try_from(bytes).map_err(|_| ColumnarError::SizeOverflow)?)
            .ok_or(ColumnarError::SizeOverflow)?;
        maximum_batch = maximum_batch.max(
            bytes
                .checked_add(BUFFER_COUNT * (ALIGNMENT - 1))
                .and_then(|value| value.checked_add(MAXIMUM_MESSAGE_BYTES))
                .ok_or(ColumnarError::SizeOverflow)?,
        );
        start = end;
    }
    Ok(Estimates {
        decoded,
        maximum_batch,
    })
}
