use std::{io::Write, sync::Arc};

use crate::{CellPatchAssignment, CellPatchAssignmentMode, CellPatchLink};
use arrow::{
    array::{ArrayRef, StringBuilder, UInt64Array, UInt64Builder},
    buffer::{BooleanBuffer, NullBuffer},
    datatypes::Schema,
    record_batch::RecordBatch,
};

use super::super::super::physical::enforce_writer_budgets;
use super::super::writer::{enforce_footer_bound, write_batches, write_rows};
use super::profile::{assignment_schema, edge_schema, EDGE_BUFFERS};
use crate::columnar::{
    arrow::{
        columns::{buffer_count, estimate_batches, writer_estimates},
        profile::RECORD_BATCH_ROWS,
    },
    multiscale::{edge_decoded_bytes, validate_cell_patch_domain},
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
    enforce_footer_bound(link.edge_count())?;
    let (decoded, maximum_batch) = estimate_batches(
        link.edges()
            .chunks(RECORD_BATCH_ROWS)
            .map(edge_decoded_bytes),
        EDGE_BUFFERS,
    )?;
    enforce_writer_budgets(link.edge_count(), decoded, maximum_batch, budgets)?;
    let schema = edge_schema(link)?;
    write_batches(
        output,
        &schema,
        link.edge_count(),
        budgets,
        |schema, start, end| build_edge_batch(schema, link, start, end),
    )
}

fn build_edge_batch(
    schema: &Schema,
    link: &CellPatchLink,
    start: usize,
    end: usize,
) -> Result<RecordBatch, ColumnarError> {
    let selected = link
        .edges()
        .get(start..end)
        .ok_or(ColumnarError::SizeOverflow)?;
    let patch_text = selected.iter().try_fold(0_usize, |total, row| {
        total
            .checked_add(row.patch_id().as_str().len())
            .ok_or(ColumnarError::SizeOverflow)
    })?;
    let mut assignment_rows = UInt64Builder::with_capacity(selected.len());
    let mut patch_ids = StringBuilder::with_capacity(selected.len(), patch_text);
    let mut numerators = Vec::new();
    numerators
        .try_reserve_exact(selected.len())
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: selected.len().saturating_mul(size_of::<u64>()),
        })?;
    let mut denominators = Vec::new();
    denominators
        .try_reserve_exact(selected.len())
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: selected.len().saturating_mul(size_of::<u64>()),
        })?;
    for row in selected {
        assignment_rows.append_value(row.assignment_row());
        patch_ids.append_value(row.patch_id().as_str());
        numerators.push(row.weight().map_or(0, |weight| weight.numerator()));
        denominators.push(row.weight().map_or(0, |weight| weight.denominator()));
    }
    let validity = explicit_weight_validity(link.mode(), selected.len())?;
    let numerator_array = UInt64Array::new(numerators.into(), Some(validity.clone()));
    let denominator_array = UInt64Array::new(denominators.into(), Some(validity));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(assignment_rows.finish()),
        Arc::new(patch_ids.finish()),
        Arc::new(numerator_array),
        Arc::new(denominator_array),
    ];
    RecordBatch::try_new(Arc::new(schema.clone()), columns).map_err(|_| ColumnarError::ArrowWriter)
}

fn explicit_weight_validity(
    mode: CellPatchAssignmentMode,
    rows: usize,
) -> Result<NullBuffer, ColumnarError> {
    let byte_count = rows
        .checked_add(7)
        .map(|value| value / 8)
        .ok_or(ColumnarError::SizeOverflow)?;
    let bytes = vec![
        match mode {
            CellPatchAssignmentMode::ContainedShared => 0,
            CellPatchAssignmentMode::DeclaredWeightedInterpolation => u8::MAX,
        };
        byte_count
    ];
    Ok(NullBuffer::new(BooleanBuffer::new(bytes.into(), 0, rows)))
}
