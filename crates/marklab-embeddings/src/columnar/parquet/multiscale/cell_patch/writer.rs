use std::io::Write;

use crate::{CellPatchAssignment, CellPatchEdge, CellPatchLink};

use super::super::writer_resources::enforce_footer_bound;
use super::profile::{
    assignment_schema, edge_schema, writer_properties, CellPatchParquetProfile, ASSIGNMENT_ROOT,
    EDGE_ROOT,
};
use crate::columnar::{
    logical::LogicalRow,
    multiscale::validate_cell_patch_domain,
    parquet::columns::{write_rows, writer_estimates},
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

/// Write the exact deterministic Parquet cell-patch assignment-table profile.
pub fn write_cell_patch_assignment_table_parquet(
    output: &mut (dyn Write + Send),
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_cell_patch_domain(link)?;
    let rows = link.assignments();
    enforce_footer_bound(rows.len())?;
    writer_estimates(rows, CellPatchAssignment::COLUMNS.len())?.enforce(budgets)?;
    let properties = writer_properties(CellPatchParquetProfile::Assignment, link)?;
    write_rows(
        output,
        assignment_schema(),
        properties,
        ASSIGNMENT_ROOT,
        rows,
        budgets,
    )
}

/// Write the exact deterministic Parquet cell-patch edge-table profile.
pub fn write_cell_patch_edge_table_parquet(
    output: &mut (dyn Write + Send),
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_cell_patch_domain(link)?;
    let rows = link.edges();
    enforce_footer_bound(rows.len())?;
    writer_estimates(rows, CellPatchEdge::COLUMNS.len())?.enforce(budgets)?;
    let properties = writer_properties(CellPatchParquetProfile::Edge, link)?;
    write_rows(output, edge_schema(), properties, EDGE_ROOT, rows, budgets)
}
