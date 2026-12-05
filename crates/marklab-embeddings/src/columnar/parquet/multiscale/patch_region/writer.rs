use std::io::Write;

use crate::{PatchRegionDeclaration, PatchRegionLink};

use super::super::writer_resources::enforce_footer_bound;
use super::profile::{schema, writer_properties, ROOT};
use crate::columnar::{
    logical::LogicalRow,
    multiscale::validate_patch_region_domain,
    parquet::columns::{write_rows, writer_estimates},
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
    writer_estimates(rows, PatchRegionDeclaration::COLUMNS.len())?.enforce(budgets)?;
    let properties = writer_properties(link)?;
    write_rows(output, schema(), properties, ROOT, rows, budgets)
}
