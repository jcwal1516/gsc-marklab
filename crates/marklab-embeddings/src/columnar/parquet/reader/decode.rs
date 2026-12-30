use std::io::{Read, Seek};

use crate::{
    table::EmbeddingQcAccumulator, CellEmbeddingRowLink, CellEmbeddingTable, EmbeddingQcSummary,
    ExpectedCellSet, VerifiedCellEmbeddingArtifactGraph,
};

use super::super::{
    memory::decode_peak, physical::visit_row_groups, preflight::PreparedCellEmbeddingParquet,
    profile::embedding_schema,
};
use crate::columnar::{
    enforce_retained_budget, estimate_materialized_table_bytes,
    stock::{
        materialize_cell_table, scan_cell_table, visit_cell_embedding_batch, CellBatchFailures,
        CellRowVisitor,
    },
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
    row_count: ColumnarError::Parquet {
        reason: ParquetFailure::InvalidRowCount,
    },
    logical_digest: ColumnarError::Parquet {
        reason: ParquetFailure::LogicalDigestMismatch,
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
    let table_bytes = estimate_materialized_table_bytes(expected, dimension)?;
    enforce_decode_peak(&prepared, dimension, table_bytes, budgets)?;
    materialize_cell_table(
        expected,
        graph,
        dimension,
        declared_logical_digest,
        budgets,
        FAILURES,
        |visit| {
            visit_rows(
                source, expected, row_link, dimension, &prepared, budgets, visit,
            )
        },
    )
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
    enforce_decode_peak(
        &prepared,
        dimension,
        size_of::<EmbeddingQcAccumulator>(),
        budgets,
    )?;
    scan_cell_table(
        expected,
        graph,
        dimension,
        declared_logical_digest,
        FAILURES,
        |visit| {
            visit_rows(
                source, expected, row_link, dimension, &prepared, budgets, visit,
            )
        },
    )
}

/// Runs before the caller allocates the `held` bytes.
fn enforce_decode_peak(
    prepared: &PreparedCellEmbeddingParquet,
    dimension: u32,
    held: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let peak = decode_peak(&prepared.metadata, &embedding_schema(dimension)?, held)?;
    enforce_retained_budget(peak.max(prepared.summary.retained_preflight_bytes), budgets)
}

fn visit_rows<R: Read + Seek + ?Sized>(
    source: &mut R,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    dimension: u32,
    prepared: &PreparedCellEmbeddingParquet,
    budgets: EmbeddingColumnarBudgets,
    mut visit: CellRowVisitor<'_>,
) -> Result<(), ColumnarError> {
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
        return Err(FAILURES.row_count);
    }
    Ok(())
}
