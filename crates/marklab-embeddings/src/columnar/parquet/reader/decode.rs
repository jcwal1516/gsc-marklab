use std::io::{Read, Seek};

use arrow::array::{Array, FixedSizeListArray, Float32Array, StringArray};

use crate::{
    table::EmbeddingQcAccumulator, CellEmbeddingRowLink, CellEmbeddingTable, EmbeddingQcSummary,
    EmbeddingStatus, ExpectedCellSet, VerifiedCellEmbeddingArtifactGraph,
};

use super::{
    super::{
        physical::visit_row_groups, preflight::PreparedCellEmbeddingParquet,
        profile::embedding_schema,
    },
    record::{map_table_construction_error, parquet_failure, parse_embedding_status},
    resources::{estimate_group_peak, estimate_maximum_group_peak},
};
use crate::columnar::{
    enforce_retained_budget, estimate_materialized_table_bytes, ColumnarError,
    EmbeddingColumnarBudgets, ParquetFailure,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn materialize_cell_embedding_table_parquet<R: Read + Seek + ?Sized>(
    source: &mut R,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    dimension: u32,
    declared_logical_digest: marklab_project::ContentDigest,
    prepared: PreparedCellEmbeddingParquet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingTable, ColumnarError> {
    let final_table_bytes = estimate_materialized_table_bytes(expected, dimension)?;
    let maximum_group_peak = estimate_maximum_group_peak(&prepared, dimension)?;
    let metadata_bytes = prepared
        .metadata
        .memory_size()
        .checked_mul(2)
        .ok_or(ColumnarError::SizeOverflow)?;
    let materialization_peak = final_table_bytes
        .checked_add(metadata_bytes)
        .and_then(|value| value.checked_add(maximum_group_peak))
        .and_then(|value| value.checked_add(64 * 1024))
        .ok_or(ColumnarError::SizeOverflow)?;
    let required_retained = materialization_peak.max(prepared.summary.retained_preflight_bytes);
    enforce_retained_budget(required_retained, budgets)?;

    let component_count = expected
        .cells()
        .len()
        .checked_mul(usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?)
        .ok_or(ColumnarError::SizeOverflow)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(component_count)
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: component_count.saturating_mul(size_of::<f32>()),
        })?;
    let mut statuses = Vec::new();
    statuses
        .try_reserve_exact(expected.cells().len())
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: expected
                .cells()
                .len()
                .saturating_mul(size_of::<EmbeddingStatus>()),
        })?;

    visit_cell_embedding_table_parquet(
        source,
        expected,
        row_link,
        dimension,
        prepared,
        budgets,
        |_, status, vector| {
            statuses.push(status);
            values.extend_from_slice(vector);
            Ok(())
        },
    )?;
    if values.len() != component_count || statuses.len() != expected.cells().len() {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    let table = CellEmbeddingTable::from_physical_values(
        dimension,
        expected,
        graph.expected_cells_artifact_id,
        graph.provenance_artifact_id,
        graph.row_link_logical_digest,
        Some(statuses),
        values,
        budgets.maximum_retained_bytes(),
    )
    .map_err(map_table_construction_error)?;
    if table.qc_summary().logical_digest() != declared_logical_digest {
        return Err(parquet_failure(ParquetFailure::LogicalDigestMismatch));
    }
    Ok(table)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_cell_embedding_table_parquet<R: Read + Seek + ?Sized>(
    source: &mut R,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    dimension: u32,
    declared_logical_digest: marklab_project::ContentDigest,
    prepared: PreparedCellEmbeddingParquet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<EmbeddingQcSummary, ColumnarError> {
    let maximum_group_peak = estimate_maximum_group_peak(&prepared, dimension)?;
    let metadata_bytes = prepared
        .metadata
        .memory_size()
        .checked_mul(2)
        .ok_or(ColumnarError::SizeOverflow)?;
    let scan_peak = metadata_bytes
        .checked_add(maximum_group_peak)
        .and_then(|value| value.checked_add(64 * 1024))
        .and_then(|value| value.checked_add(size_of::<EmbeddingQcAccumulator>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    enforce_retained_budget(
        scan_peak.max(prepared.summary.retained_preflight_bytes),
        budgets,
    )?;
    let mut accumulator = EmbeddingQcAccumulator::new(
        graph.expected_cells_artifact_id,
        graph.provenance_artifact_id,
        graph.row_link_logical_digest,
        dimension,
        expected.cells().len(),
    )
    .map_err(map_table_construction_error)?;
    visit_cell_embedding_table_parquet(
        source,
        expected,
        row_link,
        dimension,
        prepared,
        budgets,
        |cell_id, status, vector| {
            accumulator
                .push(
                    cell_id,
                    status,
                    (status == EmbeddingStatus::Present).then_some(vector),
                )
                .map_err(map_table_construction_error)
        },
    )?;
    let summary = accumulator.finish().map_err(map_table_construction_error)?;
    if summary.logical_digest() != declared_logical_digest {
        return Err(parquet_failure(ParquetFailure::LogicalDigestMismatch));
    }
    Ok(summary)
}

fn visit_cell_embedding_table_parquet<R, F>(
    source: &mut R,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    dimension: u32,
    prepared: PreparedCellEmbeddingParquet,
    budgets: EmbeddingColumnarBudgets,
    mut visit: F,
) -> Result<(), ColumnarError>
where
    R: Read + Seek + ?Sized,
    F: FnMut(&marklab_data::CellId, EmbeddingStatus, &[f32]) -> Result<(), ColumnarError>,
{
    let global_row = visit_row_groups(
        source,
        &prepared.metadata,
        embedding_schema(dimension)?,
        |group, _| estimate_group_peak(group, dimension),
        budgets,
        |batch, global_row| {
            validate_batch(batch, expected, row_link, dimension, global_row, &mut visit)
        },
    )?;
    if global_row != expected.cells().len() {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    Ok(())
}

fn validate_batch<F>(
    batch: &arrow::record_batch::RecordBatch,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    dimension: u32,
    global_row: &mut usize,
    visit: &mut F,
) -> Result<(), ColumnarError>
where
    F: FnMut(&marklab_data::CellId, EmbeddingStatus, &[f32]) -> Result<(), ColumnarError>,
{
    if batch.num_columns() != 3 {
        return Err(parquet_failure(ParquetFailure::StockDecode));
    }
    for column in batch.columns() {
        column
            .to_data()
            .validate_full()
            .map_err(|_| parquet_failure(ParquetFailure::StockDecode))?;
    }
    let cells = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    let embeddings = batch
        .column(1)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    let components = embeddings
        .values()
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    let status_values = batch
        .column(2)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    if cells.null_count() != 0
        || embeddings.null_count() != 0
        || components.null_count() != 0
        || status_values.null_count() != 0
        || embeddings.value_length()
            != i32::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?
    {
        return Err(parquet_failure(ParquetFailure::StockDecode));
    }
    let dimension = usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?;
    for local_row in 0..batch.num_rows() {
        let expected_cell = expected
            .cells()
            .get(*global_row)
            .ok_or_else(|| parquet_failure(ParquetFailure::InvalidCellOrder))?;
        let link = row_link
            .entries()
            .get(*global_row)
            .ok_or_else(|| parquet_failure(ParquetFailure::InvalidCellOrder))?;
        if cells.value(local_row) != expected_cell.as_str() || link.cell_id() != expected_cell {
            return Err(parquet_failure(ParquetFailure::InvalidCellOrder));
        }
        let status = parse_embedding_status(status_values.value(local_row))?;
        if status != link.status() {
            return Err(parquet_failure(ParquetFailure::InvalidStatus));
        }
        let start = embeddings.value_offset_at(local_row);
        let end = start
            .checked_add(dimension)
            .ok_or(ColumnarError::SizeOverflow)?;
        let vector = components
            .values()
            .get(start..end)
            .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
        if vector.iter().any(|value| {
            !value.is_finite()
                || (*value == 0.0 && value.to_bits() != 0)
                || (status != EmbeddingStatus::Present && value.to_bits() != 0)
        }) {
            return Err(parquet_failure(ParquetFailure::InvalidComponent));
        }
        visit(expected_cell, status, vector)?;
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}
