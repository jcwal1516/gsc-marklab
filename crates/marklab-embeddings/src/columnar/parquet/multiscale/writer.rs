use std::io::Write;

use crate::{ExpectedPatchSet, PatchEmbeddingContext, PatchFootprintSet, PatchOverlapGraph};

use super::profile::{footprint_schema, overlap_schema, writer_properties, SpatialParquetProfile};
use super::writer_resources::enforce_footer_bound;
use crate::columnar::{
    multiscale::{validate_footprint_domain, validate_overlap_domain},
    parquet::columns::{write_rows, writer_estimates, WriterEstimates},
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

/// Both spatial writers charge writer metadata for three column chunks per row group, the
/// footprint layout; the overlap layout has two. Kept as is so that every writer budget edge
/// stays where it is.
const METADATA_COLUMNS: usize = 3;

/// Write the exact deterministic Parquet profile for a patch-footprint set.
pub fn write_patch_footprint_set_parquet(
    output: &mut (dyn Write + Send),
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_footprint_domain(expected, context, footprints)?;
    let profile = SpatialParquetProfile::Footprint;
    let rows = footprints.footprints();
    enforce_footer_bound(rows.len())?;
    let estimates = writer_estimates(rows, METADATA_COLUMNS)?;
    enforce_writer_estimates(rows.len(), estimates, budgets)?;
    let properties = writer_properties(profile, expected, footprints, None);
    let schema = footprint_schema();
    write_rows(output, schema, properties, profile.root(), rows, budgets)
}

/// Write the exact deterministic Parquet profile for a patch-overlap graph.
pub fn write_patch_overlap_graph_parquet(
    output: &mut (dyn Write + Send),
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_overlap_domain(expected, context, footprints, overlap)?;
    let profile = SpatialParquetProfile::Overlap;
    let rows = overlap.edges();
    enforce_footer_bound(rows.len())?;
    let estimates = writer_estimates(rows, METADATA_COLUMNS)?;
    enforce_writer_estimates(rows.len(), estimates, budgets)?;
    let properties = writer_properties(profile, expected, footprints, Some(overlap));
    let schema = overlap_schema();
    write_rows(output, schema, properties, profile.root(), rows, budgets)
}

fn enforce_writer_estimates(
    _row_count: usize,
    estimates: WriterEstimates,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    estimates.enforce(budgets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columnar::parquet::{
        columns::{estimate_writer, ChunkEstimate},
        writer::{estimate_metadata_retained_bytes, WRITER_FIXED_RETAINED_BYTES},
    };

    #[test]
    fn scalar_profile_memory_oracles_drive_exact_and_one_short_edges() {
        let footprint_decoded = 3 + 4 * 4 + 3 * 14 + 3 * 16;
        let footprint_uncompressed = 3 * 20 + 3 * 14;
        let footprint = estimate_writer(
            3,
            3,
            METADATA_COLUMNS,
            std::iter::once(Ok(ChunkEstimate {
                decoded_bytes: footprint_decoded,
                input_batch_bytes: footprint_decoded,
                uncompressed_value_bytes: footprint_uncompressed,
            })),
        )
        .expect("footprint estimate");
        assert_eq!(
            footprint,
            oracle(3, 3, footprint_decoded, footprint_uncompressed)
        );
        assert_exact_and_one_short(3, footprint);

        let overlap_decoded = 2 + 2 * 3 * 4 + 4 * 14;
        let overlap_uncompressed = 2 * 8 + 4 * 14;
        let overlap = estimate_writer(
            2,
            2,
            METADATA_COLUMNS,
            std::iter::once(Ok(ChunkEstimate {
                decoded_bytes: overlap_decoded,
                input_batch_bytes: overlap_decoded,
                uncompressed_value_bytes: overlap_uncompressed,
            })),
        )
        .expect("overlap estimate");
        assert_eq!(overlap, oracle(2, 2, overlap_decoded, overlap_uncompressed));
        assert_exact_and_one_short(2, overlap);
    }

    fn oracle(
        rows: usize,
        columns: usize,
        input_batch: usize,
        uncompressed: usize,
    ) -> WriterEstimates {
        let page_overhead = rows * columns * (1024 + 4 * size_of::<bytes::Bytes>());
        let encoder_workspace = rows * 16;
        let retained_chunks = uncompressed * 2 + page_overhead;
        let page_transient = uncompressed * 4;
        let row_group_bytes = input_batch
            + encoder_workspace
            + retained_chunks
            + page_transient
            + WRITER_FIXED_RETAINED_BYTES;
        let metadata = estimate_metadata_retained_bytes(1).expect("metadata estimate");
        WriterEstimates {
            decoded_bytes: input_batch as u64,
            row_group_bytes,
            retained_bytes: (row_group_bytes + metadata)
                .max(metadata + WRITER_FIXED_RETAINED_BYTES),
        }
    }

    fn assert_exact_and_one_short(row_count: usize, estimates: WriterEstimates) {
        let exact = EmbeddingColumnarBudgets::new(
            u64::MAX,
            estimates.retained_bytes,
            estimates.row_group_bytes,
            estimates.decoded_bytes,
        );
        assert_eq!(
            enforce_writer_estimates(row_count, estimates, exact),
            Ok(())
        );
        let decoded_short = EmbeddingColumnarBudgets::new(
            u64::MAX,
            estimates.retained_bytes,
            estimates.row_group_bytes,
            estimates.decoded_bytes - 1,
        );
        assert!(matches!(
            enforce_writer_estimates(row_count, estimates, decoded_short),
            Err(ColumnarError::DecodedByteBudgetExceeded { .. })
        ));
        let group_short = EmbeddingColumnarBudgets::new(
            u64::MAX,
            estimates.retained_bytes,
            estimates.row_group_bytes - 1,
            estimates.decoded_bytes,
        );
        assert!(matches!(
            enforce_writer_estimates(row_count, estimates, group_short),
            Err(ColumnarError::RowGroupByteBudgetExceeded { .. })
        ));
        let retained_short = EmbeddingColumnarBudgets::new(
            u64::MAX,
            estimates.retained_bytes - 1,
            estimates.row_group_bytes,
            estimates.decoded_bytes,
        );
        assert!(matches!(
            enforce_writer_estimates(row_count, estimates, retained_short),
            Err(ColumnarError::RetainedByteBudgetExceeded { .. })
        ));
    }
}
