use std::io::Write;

use crate::CellPatchLink;

use super::profile::{assignment_schema, edge_schema, writer_properties};
use crate::columnar::{
    multiscale::{validate_cell_patch_domain, CellPatchTable},
    parquet::columns::{write_rows, writer_estimates},
    ColumnarError, EmbeddingColumnarBudgets, SpatialColumnarWriteSummary,
};

pub fn write_cell_patch_assignment_table_parquet(
    output: &mut (dyn Write + Send),
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_cell_patch_domain(link)?;
    let rows = link.assignments();
    writer_estimates(rows)?.enforce(budgets)?;
    let properties = writer_properties(CellPatchTable::Assignment, link)?;
    write_rows(output, assignment_schema(), properties, rows, budgets)
}

pub fn write_cell_patch_edge_table_parquet(
    output: &mut (dyn Write + Send),
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<SpatialColumnarWriteSummary, ColumnarError> {
    validate_cell_patch_domain(link)?;
    let rows = link.edges();
    writer_estimates(rows)?.enforce(budgets)?;
    let properties = writer_properties(CellPatchTable::Edge, link)?;
    write_rows(output, edge_schema(), properties, rows, budgets)
}
