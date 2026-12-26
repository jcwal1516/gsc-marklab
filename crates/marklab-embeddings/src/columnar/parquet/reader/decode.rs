use std::io::{Read, Seek};

use crate::{
    table::EmbeddingQcAccumulator, CellEmbeddingRowLink, CellEmbeddingTable, EmbeddingQcSummary,
    EmbeddingStatus, ExpectedCellSet, VerifiedCellEmbeddingArtifactGraph,
};

use super::{
    super::{
        memory::decode_peak, physical::visit_row_groups, preflight::PreparedCellEmbeddingParquet,
        profile::embedding_schema,
    },
    record::parquet_failure,
};
use crate::columnar::{
    enforce_retained_budget, estimate_materialized_table_bytes,
    stock::{visit_cell_embedding_batch, CellBatchFailures},
    ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
};

const FAILURES: CellBatchFailures = CellBatchFailures {
    stock_decode: ColumnarError::Parquet {
        reason: ParquetFailure::StockDecode,
    },
    cell_order: ColumnarError::Parquet {
        reason: ParquetFailure::InvalidCellOrder,
    },
    status: ColumnarError::Parquet {
        reason: ParquetFailure::InvalidStatus,
    },
    component: ColumnarError::Parquet {
        reason: ParquetFailure::InvalidComponent,
    },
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
    let materialization_peak = decode_peak(
        &prepared.metadata,
        &embedding_schema(dimension)?,
        final_table_bytes,
    )?;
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
    .map_err(|error| FAILURES.table_construction(error))?;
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
    let scan_peak = decode_peak(
        &prepared.metadata,
        &embedding_schema(dimension)?,
        size_of::<EmbeddingQcAccumulator>(),
    )?;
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
    .map_err(|error| FAILURES.table_construction(error))?;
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
                .map_err(|error| FAILURES.table_construction(error))
        },
    )?;
    let summary = accumulator
        .finish()
        .map_err(|error| FAILURES.table_construction(error))?;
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
        budgets,
        |batch, global_row| {
            visit_cell_embedding_batch(
                batch, expected, row_link, dimension, FAILURES, global_row, &mut visit,
            )
        },
    )?;
    if global_row != expected.cells().len() {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    Ok(())
}
