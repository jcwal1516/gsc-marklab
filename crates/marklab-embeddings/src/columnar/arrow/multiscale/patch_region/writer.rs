use crate::columnar::arrow::multiscale::writer::enforce_footer_bound;
use std::io::Write;

use crate::{PatchRegionDeclaration, PatchRegionLink};

use super::super::super::physical::{enforce_writer_budgets, write_record_batches};
use super::profile::schema;
use crate::columnar::{
    arrow::columns::{buffer_count, writer_estimates},
    logical::build_record_batch,
    multiscale::validate_patch_region_domain,
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

/// Write the exact deterministic Arrow IPC patch-region-link profile.
pub fn write_patch_region_link_arrow(
    output: &mut dyn Write,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_patch_region_domain(link)?;
    let rows = link.nonzero_relations();
    enforce_footer_bound(rows.len())?;
    let (decoded, maximum_batch) =
        writer_estimates(rows, buffer_count::<PatchRegionDeclaration>())?;
    enforce_writer_budgets(rows.len(), decoded, maximum_batch, budgets)?;
    let schema = schema(link)?;
    let encoded = write_record_batches(
        output,
        &schema,
        rows.len(),
        budgets,
        |schema, start, end| {
            let batch = rows.get(start..end).ok_or(ColumnarError::SizeOverflow)?;
            build_record_batch(schema, batch, ColumnarError::ArrowWriter)
        },
    )?;
    Ok(SpatialColumnarWriteSummary::new(
        encoded.content_digest,
        encoded.encoded_byte_len,
        encoded.row_count,
    ))
}
