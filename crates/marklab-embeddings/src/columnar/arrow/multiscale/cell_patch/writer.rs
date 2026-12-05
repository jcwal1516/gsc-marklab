use std::io::Write;

use crate::{CellPatchAssignment, CellPatchEdge, CellPatchLink};

use super::super::super::physical::enforce_writer_budgets;
use super::super::writer::{enforce_footer_bound, write_rows};
use super::profile::{assignment_schema, edge_schema};
use crate::columnar::{
    arrow::columns::{buffer_count, writer_estimates},
    multiscale::validate_cell_patch_domain,
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

/// Write the exact deterministic Arrow IPC cell-patch assignment-table profile.
pub fn write_cell_patch_assignment_table_arrow(
    output: &mut dyn Write,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_cell_patch_domain(link)?;
    let rows = link.assignments();
    enforce_footer_bound(rows.len())?;
    let (decoded, maximum_batch) = writer_estimates(rows, buffer_count::<CellPatchAssignment>())?;
    enforce_writer_budgets(rows.len(), decoded, maximum_batch, budgets)?;
    write_rows(output, &assignment_schema(link)?, rows, budgets)
}

/// Write the exact deterministic Arrow IPC cell-patch edge-table profile.
pub fn write_cell_patch_edge_table_arrow(
    output: &mut dyn Write,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_cell_patch_domain(link)?;
    let rows = link.edges();
    enforce_footer_bound(rows.len())?;
    let (decoded, maximum_batch) = writer_estimates(rows, buffer_count::<CellPatchEdge>())?;
    enforce_writer_budgets(rows.len(), decoded, maximum_batch, budgets)?;
    write_rows(output, &edge_schema(link)?, rows, budgets)
}
