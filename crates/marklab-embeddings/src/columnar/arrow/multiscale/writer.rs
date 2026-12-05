use std::io::Write;

use arrow::{datatypes::Schema, record_batch::RecordBatch};

use crate::{ExpectedPatchSet, PatchEmbeddingContext, PatchFootprintSet, PatchOverlapGraph};

#[cfg(test)]
use super::super::profile::{ALIGNMENT, MAXIMUM_MESSAGE_BYTES};
#[cfg(test)]
use crate::columnar::logical::decoded_spatial_chunk_bytes;

use super::{
    super::physical::{enforce_writer_budgets, write_record_batches},
    super::profile::{MAXIMUM_FOOTER_BYTES, RECORD_BATCH_ROWS},
    profile::{footprint_schema, overlap_schema},
};
use crate::columnar::{
    arrow::columns::writer_estimates,
    logical::{build_record_batch, LogicalRow},
    multiscale::{validate_footprint_domain, validate_overlap_domain},
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

/// Both spatial writers pad seven body buffers per record batch, the footprint layout; the overlap
/// layout has six. Kept as is so that every writer budget edge stays where it is.
const PADDED_BUFFERS: usize = 7;

/// Write the exact deterministic Arrow IPC profile for a patch-footprint set.
pub fn write_patch_footprint_set_arrow(
    output: &mut dyn Write,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_footprint_domain(expected, context, footprints)?;
    let rows = footprints.footprints();
    enforce_footer_bound(rows.len())?;
    let estimates = estimate(rows)?;
    enforce_writer_estimates(rows.len(), estimates, budgets)?;
    let schema = footprint_schema(expected, context, footprints)?;
    write_rows(output, &schema, rows, budgets)
}

/// Write the exact deterministic Arrow IPC profile for a patch-overlap graph.
pub fn write_patch_overlap_graph_arrow(
    output: &mut dyn Write,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_overlap_domain(expected, context, footprints, overlap)?;
    let rows = overlap.edges();
    enforce_footer_bound(rows.len())?;
    let estimates = estimate(rows)?;
    enforce_writer_estimates(rows.len(), estimates, budgets)?;
    let schema = overlap_schema(expected, context, footprints, overlap)?;
    write_rows(output, &schema, rows, budgets)
}

/// Write the canonical rows of a profile in record batches.
pub(super) fn write_rows<R: LogicalRow>(
    output: &mut dyn Write,
    schema: &Schema,
    rows: &[R],
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    write_batches(output, schema, rows.len(), budgets, |schema, start, end| {
        let batch = rows.get(start..end).ok_or(ColumnarError::SizeOverflow)?;
        build_record_batch(schema, batch, ColumnarError::ArrowWriter)
    })
}

/// Write `row_count` rows in the record batches `build_batch` makes for each row range.
pub(super) fn write_batches(
    output: &mut dyn Write,
    schema: &Schema,
    row_count: usize,
    budgets: EmbeddingColumnarBudgets,
    build_batch: impl FnMut(&Schema, usize, usize) -> Result<RecordBatch, ColumnarError>,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    let encoded = write_record_batches(output, schema, row_count, budgets, build_batch)?;
    Ok(SpatialColumnarWriteSummary::new(
        encoded.content_digest,
        encoded.encoded_byte_len,
        encoded.row_count,
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WriterEstimates {
    decoded_bytes: u64,
    maximum_batch_bytes: usize,
}

fn estimate<R: LogicalRow>(rows: &[R]) -> Result<WriterEstimates, ColumnarError> {
    let (decoded_bytes, maximum_batch_bytes) = writer_estimates(rows, PADDED_BUFFERS)?;
    Ok(WriterEstimates {
        decoded_bytes,
        maximum_batch_bytes,
    })
}

fn enforce_writer_estimates(
    row_count: usize,
    estimates: WriterEstimates,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    enforce_writer_budgets(
        row_count,
        estimates.decoded_bytes,
        estimates.maximum_batch_bytes,
        budgets,
    )
}

fn estimated_footer_bytes(row_count: usize) -> Result<usize, ColumnarError> {
    const FOOTER_BASE_BYTES: usize = 64 * 1024;
    FOOTER_BASE_BYTES
        .checked_add(
            row_count
                .div_ceil(RECORD_BATCH_ROWS)
                .checked_mul(size_of::<arrow_ipc::Block>())
                .ok_or(ColumnarError::SizeOverflow)?,
        )
        .ok_or(ColumnarError::SizeOverflow)
}

/// Reject a table whose IPC footer could exceed the profile limit: one 64 KiB schema message
/// plus one block entry per record batch.
pub(super) fn enforce_footer_bound(row_count: usize) -> Result<(), ColumnarError> {
    if estimated_footer_bytes(row_count)? > MAXIMUM_FOOTER_BYTES {
        return Err(ColumnarError::ArrowWriter);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footer_bound_accepts_the_last_group_and_rejects_the_next() {
        let group_bytes = size_of::<arrow_ipc::Block>();
        let maximum_groups = (MAXIMUM_FOOTER_BYTES - 64 * 1024) / group_bytes;
        let maximum_rows = maximum_groups * RECORD_BATCH_ROWS;
        assert!(
            estimated_footer_bytes(maximum_rows).expect("accepted footer") <= MAXIMUM_FOOTER_BYTES
        );
        assert!(
            estimated_footer_bytes(maximum_rows + 1).expect("rejected footer")
                > MAXIMUM_FOOTER_BYTES
        );
    }

    #[test]
    fn scalar_batch_oracles_drive_exact_and_one_short_budget_edges() {
        let footprint_decoded = 3 + 4 * 4 + 3 * 14 + 3 * 16;
        assert_eq!(
            decoded_spatial_chunk_bytes(3, 1, 3 * 14, 2),
            Ok(footprint_decoded)
        );
        let footprint_batch = footprint_decoded + 7 * (ALIGNMENT - 1) + MAXIMUM_MESSAGE_BYTES;
        let footprint = WriterEstimates {
            decoded_bytes: footprint_decoded as u64,
            maximum_batch_bytes: footprint_batch,
        };
        assert_exact_and_one_short(3, footprint);

        let overlap_decoded = 2 + 2 * 3 * 4 + 4 * 14;
        assert_eq!(
            decoded_spatial_chunk_bytes(2, 2, 4 * 14, 0),
            Ok(overlap_decoded)
        );
        let overlap_batch = overlap_decoded + 7 * (ALIGNMENT - 1) + MAXIMUM_MESSAGE_BYTES;
        let overlap = WriterEstimates {
            decoded_bytes: overlap_decoded as u64,
            maximum_batch_bytes: overlap_batch,
        };
        assert_exact_and_one_short(2, overlap);
    }

    fn assert_exact_and_one_short(row_count: usize, estimates: WriterEstimates) {
        let record_blocks = row_count.div_ceil(RECORD_BATCH_ROWS) * size_of::<arrow_ipc::Block>();
        let block_capacity = record_blocks * 2 + size_of::<Vec<arrow_ipc::Block>>();
        let batch_peak = estimates.maximum_batch_bytes * 2 + block_capacity;
        let footer_peak =
            (record_blocks + MAXIMUM_MESSAGE_BYTES) * 2 + block_capacity + MAXIMUM_MESSAGE_BYTES;
        let retained = batch_peak.max(footer_peak);
        let exact = EmbeddingColumnarBudgets::new(
            u64::MAX,
            retained,
            estimates.maximum_batch_bytes,
            estimates.decoded_bytes,
        );
        assert_eq!(
            enforce_writer_estimates(row_count, estimates, exact),
            Ok(())
        );
        let decoded_short = EmbeddingColumnarBudgets::new(
            u64::MAX,
            retained,
            estimates.maximum_batch_bytes,
            estimates.decoded_bytes - 1,
        );
        assert!(matches!(
            enforce_writer_estimates(row_count, estimates, decoded_short),
            Err(ColumnarError::DecodedByteBudgetExceeded { .. })
        ));
        let group_short = EmbeddingColumnarBudgets::new(
            u64::MAX,
            retained,
            estimates.maximum_batch_bytes - 1,
            estimates.decoded_bytes,
        );
        assert!(matches!(
            enforce_writer_estimates(row_count, estimates, group_short),
            Err(ColumnarError::RowGroupByteBudgetExceeded { .. })
        ));
        let retained_short = EmbeddingColumnarBudgets::new(
            u64::MAX,
            retained - 1,
            estimates.maximum_batch_bytes,
            estimates.decoded_bytes,
        );
        assert!(matches!(
            enforce_writer_estimates(row_count, estimates, retained_short),
            Err(ColumnarError::RetainedByteBudgetExceeded { .. })
        ));
    }
}
