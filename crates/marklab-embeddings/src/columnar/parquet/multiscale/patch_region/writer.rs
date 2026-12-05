use std::{io::Write, sync::Arc};

use crate::{PatchRegionDeclaration, PatchRegionLink};

use super::super::writer_resources::enforce_footer_bound;
use super::profile::{schema, writer_properties, ROOT};
use crate::columnar::{
    logical::{build_record_batch, LogicalRow},
    multiscale::{
        enforce_decoded_budget, enforce_retained_budget, enforce_row_group_budget,
        validate_patch_region_domain,
    },
    parquet::columns::{write_row_groups, writer_estimates},
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

/// Write the exact deterministic Parquet patch-region-link profile.
pub fn write_patch_region_link_parquet(
    output: &mut (dyn Write + Send),
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_patch_region_domain(link)?;
    let rows = link.nonzero_relations();
    enforce_footer_bound(rows.len())?;
    let estimates = writer_estimates(rows, PatchRegionDeclaration::COLUMNS.len())?;
    enforce_decoded_budget(estimates.decoded_bytes, budgets)?;
    enforce_row_group_budget(estimates.row_group_bytes, budgets)?;
    enforce_retained_budget(estimates.retained_bytes, budgets)?;

    let schema = Arc::new(schema());
    let (digest, encoded_len) = write_row_groups(
        output,
        schema,
        writer_properties(link)?,
        ROOT,
        rows.len(),
        budgets,
        |schema, start, end| {
            let batch = rows.get(start..end).ok_or(ColumnarError::SizeOverflow)?;
            build_record_batch(schema, batch, ColumnarError::ParquetWriter)
        },
    )?;
    Ok(SpatialColumnarWriteSummary::new(
        digest,
        encoded_len,
        u64::try_from(rows.len()).map_err(|_| ColumnarError::SizeOverflow)?,
    ))
}
