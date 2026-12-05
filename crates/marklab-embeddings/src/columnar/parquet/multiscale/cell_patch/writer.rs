use std::{io::Write, sync::Arc};

use arrow::{
    array::{ArrayRef, StringBuilder, UInt64Builder},
    record_batch::RecordBatch,
};

use crate::{CellPatchAssignment, CellPatchAssignmentMode, CellPatchLink};

use super::super::writer_resources::enforce_footer_bound;
use super::profile::{
    assignment_schema, edge_schema, writer_properties, CellPatchParquetProfile, ASSIGNMENT_ROOT,
    EDGE_COLUMNS, EDGE_ROOT,
};
use crate::columnar::{
    logical::{text_bytes, LogicalRow},
    multiscale::{edge_decoded_bytes, validate_cell_patch_domain},
    parquet::{
        columns::{
            estimate_writer, write_row_groups, write_rows, writer_estimates, ChunkEstimate,
            WriterEstimates,
        },
        profile::ROW_GROUP_ROWS,
    },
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
    enforce_footer_bound(link.edge_count())?;
    edge_estimates(link)?.enforce(budgets)?;
    let properties = writer_properties(CellPatchParquetProfile::Edge, link)?;
    write_row_groups(
        output,
        Arc::new(edge_schema()),
        properties,
        EDGE_ROOT,
        link.edge_count(),
        budgets,
        |schema, start, end| build_edge_batch(schema, link, start, end),
    )
}

fn build_edge_batch(
    schema: &arrow::datatypes::Schema,
    link: &CellPatchLink,
    start: usize,
    end: usize,
) -> Result<RecordBatch, ColumnarError> {
    let rows = link
        .edges()
        .get(start..end)
        .ok_or(ColumnarError::SizeOverflow)?;
    let patch_text = rows.iter().try_fold(0_usize, |total, row| {
        total
            .checked_add(row.patch_id().as_str().len())
            .ok_or(ColumnarError::SizeOverflow)
    })?;
    let mut assignments = UInt64Builder::with_capacity(rows.len());
    let mut patches = StringBuilder::with_capacity(rows.len(), patch_text);
    let mut numerators = UInt64Builder::with_capacity(rows.len());
    let mut denominators = UInt64Builder::with_capacity(rows.len());
    for row in rows {
        assignments.append_value(row.assignment_row());
        patches.append_value(row.patch_id().as_str());
        match row.weight() {
            Some(weight) => {
                numerators.append_value(weight.numerator());
                denominators.append_value(weight.denominator());
            }
            None => {
                numerators.append_null();
                denominators.append_null();
            }
        }
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(assignments.finish()),
        Arc::new(patches.finish()),
        Arc::new(numerators.finish()),
        Arc::new(denominators.finish()),
    ];
    RecordBatch::try_new(Arc::new(schema.clone()), columns)
        .map_err(|_| ColumnarError::ParquetWriter)
}

/// Writer estimates of the edges: PLAIN values of the present weights and four bytes of
/// definition levels per bitmap byte, charging writer metadata for all four column chunks.
fn edge_estimates(link: &CellPatchLink) -> Result<WriterEstimates, ColumnarError> {
    // Row index and patch-ID length, plus both weights when they are present.
    let fixed = match link.mode() {
        CellPatchAssignmentMode::ContainedShared => 12,
        CellPatchAssignmentMode::DeclaredWeightedInterpolation => 28,
    };
    estimate_writer(
        link.edge_count(),
        EDGE_COLUMNS,
        EDGE_COLUMNS,
        link.edges().chunks(ROW_GROUP_ROWS).map(|rows| {
            let patch_text = text_bytes(rows, |row| row.patch_id().as_str())?;
            let plain = rows
                .len()
                .checked_mul(fixed)
                .and_then(|value| value.checked_add(patch_text))
                .ok_or(ColumnarError::SizeOverflow)?;
            let bitmap = rows
                .len()
                .checked_add(7)
                .map(|value| value / 8)
                .ok_or(ColumnarError::SizeOverflow)?;
            let levels = bitmap.checked_mul(4).ok_or(ColumnarError::SizeOverflow)?;
            let decoded = edge_decoded_bytes(rows)?;
            Ok(ChunkEstimate {
                decoded_bytes: decoded,
                input_batch_bytes: decoded,
                uncompressed_value_bytes: plain
                    .checked_add(levels)
                    .ok_or(ColumnarError::SizeOverflow)?,
            })
        }),
    )
}
