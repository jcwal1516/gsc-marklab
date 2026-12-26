use std::io::{Cursor, Read, Seek};

use arrow_ipc::reader::FileReaderBuilder;
use marklab_project::{ArtifactRecord, LocalArtifactStore, TableFormat, VerifiedReaderError};

use crate::{
    table::EmbeddingQcAccumulator, CellEmbeddingRowLink, CellEmbeddingTable, EmbeddingQcSummary,
    EmbeddingStatus, ExpectedCellSet, VerifiedCellEmbeddingArtifactGraph,
    VerifiedCellEmbeddingTableArtifact,
};

use super::{
    super::{
        admission::{admit_cell_embedding_record, CellEmbeddingRecordProfile},
        estimate_materialized_table_bytes,
        stock::{visit_cell_embedding_batch, CellBatchFailures},
        ArrowIpcFailure, CellEmbeddingTablePhysicalBindings, ColumnarError,
        EmbeddingColumnarBudgets,
    },
    preflight::{
        declared_table_logical_digest, preflight_cell_embedding_table_arrow_bytes,
        CellEmbeddingArrowPreflight,
    },
    preflight_reader::{
        declared_table_logical_digest_reader, preflight_cell_embedding_table_arrow_reader,
    },
    profile::{
        arrow_failure, embedding_schema, enforce_retained_budget, validate_shape, ENCODING_VERSION,
        SCHEMA_ID,
    },
};

const FAILURES: CellBatchFailures = CellBatchFailures {
    stock_decode: ColumnarError::Arrow {
        reason: ArrowIpcFailure::StockDecode,
    },
    cell_order: ColumnarError::Arrow {
        reason: ArrowIpcFailure::InvalidCellOrder,
    },
    status: ColumnarError::Arrow {
        reason: ArrowIpcFailure::InvalidStatus,
    },
    component: ColumnarError::Arrow {
        reason: ArrowIpcFailure::InvalidComponent,
    },
};

pub fn read_cell_embedding_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingTable, ColumnarError> {
    crate::columnar::read::<crate::columnar::ArrowIpc, crate::columnar::CellEmbeddingTableEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::CellEmbeddingTableReadContext {
            expected,
            row_link,
            graph,
        },
        budgets,
    )
}

pub fn read_cell_embedding_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingTable, VerifiedReaderError<ColumnarError>> {
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.read::<crate::columnar::ArrowIpc, crate::columnar::CellEmbeddingTableEntity>(
            &crate::columnar::CellEmbeddingTableReadContext {
                expected,
                row_link,
                graph,
            },
        )
    })
}

pub(crate) fn read_cell_embedding_table_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingTable, ColumnarError> {
    let encoded_byte_len = record.content().byte_len();
    if encoded_byte_len > budgets.maximum_file_bytes() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed: encoded_byte_len,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    let manifest_dimension =
        validate_embedding_record(record, encoded_byte_len, expected, row_link, graph)?;

    let declared_logical_digest = declared_table_logical_digest_reader(reader, budgets)?;
    let bindings = CellEmbeddingTablePhysicalBindings::new(
        graph.expected_cells_artifact_id,
        graph.provenance_artifact_id,
        graph.row_link_artifact_id,
        graph.row_link_logical_digest,
        declared_logical_digest,
    )?;
    let preflight = preflight_cell_embedding_table_arrow_reader(
        reader,
        record.content().digest(),
        expected,
        bindings,
        budgets,
    )?;
    if preflight.dimension() != manifest_dimension
        || preflight.content_digest() != record.content().digest()
        || preflight.encoded_byte_len() != record.content().byte_len()
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    materialize_cell_embedding_table_arrow(
        reader,
        expected,
        row_link,
        graph,
        bindings,
        manifest_dimension,
        declared_logical_digest,
        preflight,
        budgets,
    )
}

/// Stream-scan fully preflighted borrowed Arrow bytes without retaining the table.
pub fn scan_cell_embedding_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<EmbeddingQcSummary, ColumnarError> {
    let encoded_byte_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    if encoded_byte_len > budgets.maximum_file_bytes() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed: encoded_byte_len,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    let dimension = validate_embedding_record(record, encoded_byte_len, expected, row_link, graph)?;
    let declared_logical_digest = declared_table_logical_digest(bytes, budgets)?;
    let bindings = CellEmbeddingTablePhysicalBindings::new(
        graph.expected_cells_artifact_id,
        graph.provenance_artifact_id,
        graph.row_link_artifact_id,
        graph.row_link_logical_digest,
        declared_logical_digest,
    )?;
    let preflight = preflight_cell_embedding_table_arrow_bytes(bytes, expected, bindings, budgets)?;
    if preflight.dimension() != dimension
        || preflight.content_digest() != record.content().digest()
        || preflight.encoded_byte_len() != record.content().byte_len()
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    scan_cell_embedding_table_arrow(
        Cursor::new(bytes),
        expected,
        row_link,
        graph,
        bindings,
        dimension,
        declared_logical_digest,
        preflight,
        budgets,
    )
}

pub fn scan_cell_embedding_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<EmbeddingQcSummary, VerifiedReaderError<ColumnarError>> {
    let dimension = admit_cell_embedding_table_scan(record, expected, row_link, graph, budgets)
        .map_err(VerifiedReaderError::Callback)?;
    store.with_verified_reader(record, |reader| {
        scan_admitted_cell_embedding_table_arrow_reader(
            reader, record, expected, row_link, graph, dimension, budgets,
        )
    })
}

pub(crate) fn scan_cell_embedding_table_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<EmbeddingQcSummary, ColumnarError> {
    let dimension = admit_cell_embedding_table_scan(record, expected, row_link, graph, budgets)?;
    scan_admitted_cell_embedding_table_arrow_reader(
        reader, record, expected, row_link, graph, dimension, budgets,
    )
}

fn admit_cell_embedding_table_scan(
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<u32, ColumnarError> {
    let encoded_byte_len = record.content().byte_len();
    if encoded_byte_len > budgets.maximum_file_bytes() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed: encoded_byte_len,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    validate_embedding_record(record, encoded_byte_len, expected, row_link, graph)
}

fn scan_admitted_cell_embedding_table_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    dimension: u32,
    budgets: EmbeddingColumnarBudgets,
) -> Result<EmbeddingQcSummary, ColumnarError> {
    let declared_logical_digest = declared_table_logical_digest_reader(reader, budgets)?;
    let bindings = CellEmbeddingTablePhysicalBindings::new(
        graph.expected_cells_artifact_id,
        graph.provenance_artifact_id,
        graph.row_link_artifact_id,
        graph.row_link_logical_digest,
        declared_logical_digest,
    )?;
    let preflight = preflight_cell_embedding_table_arrow_reader(
        reader,
        record.content().digest(),
        expected,
        bindings,
        budgets,
    )?;
    if preflight.dimension() != dimension
        || preflight.content_digest() != record.content().digest()
        || preflight.encoded_byte_len() != record.content().byte_len()
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    scan_cell_embedding_table_arrow(
        reader,
        expected,
        row_link,
        graph,
        bindings,
        dimension,
        declared_logical_digest,
        preflight,
        budgets,
    )
}

pub fn verify_cell_embedding_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellEmbeddingTableArtifact, ColumnarError> {
    crate::columnar::verify::<crate::columnar::ArrowIpc, crate::columnar::CellEmbeddingTableEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::CellEmbeddingTableReadContext {
            expected,
            row_link,
            graph,
        },
        budgets,
    )
}

pub fn verify_cell_embedding_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellEmbeddingTableArtifact, VerifiedReaderError<ColumnarError>> {
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::columnar::ArrowIpc, crate::columnar::CellEmbeddingTableEntity>(
            &crate::columnar::CellEmbeddingTableReadContext {
                expected,
                row_link,
                graph,
            },
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn materialize_cell_embedding_table_arrow<R: Read + Seek>(
    source: R,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    bindings: CellEmbeddingTablePhysicalBindings,
    manifest_dimension: u32,
    declared_logical_digest: marklab_project::ContentDigest,
    preflight: CellEmbeddingArrowPreflight,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingTable, ColumnarError> {
    let final_retained_bytes = estimate_materialized_table_bytes(expected, manifest_dimension)?;
    let peak_retained_bytes = final_retained_bytes
        .checked_add(preflight.retained_preflight_bytes)
        .and_then(|value| value.checked_add(preflight.maximum_batch_decoded_bytes))
        .ok_or(ColumnarError::SizeOverflow)?;
    enforce_retained_budget(peak_retained_bytes, budgets)?;

    let component_count = expected
        .cells()
        .len()
        .checked_mul(usize::try_from(manifest_dimension).map_err(|_| ColumnarError::SizeOverflow)?)
        .ok_or(ColumnarError::SizeOverflow)?;
    let component_bytes = component_count
        .checked_mul(size_of::<f32>())
        .ok_or(ColumnarError::SizeOverflow)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(component_count)
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: component_bytes,
        })?;
    let status_bytes = expected
        .cells()
        .len()
        .checked_mul(size_of::<EmbeddingStatus>())
        .ok_or(ColumnarError::SizeOverflow)?;
    let mut statuses = Vec::new();
    statuses
        .try_reserve_exact(expected.cells().len())
        .map_err(|_| ColumnarError::AllocationFailed {
            requested: status_bytes,
        })?;

    visit_cell_embedding_table_arrow(
        source,
        expected,
        row_link,
        bindings,
        manifest_dimension,
        |_, status, vector| {
            statuses.push(status);
            values.extend_from_slice(vector);
            Ok(())
        },
    )?;
    if values.len() != component_count || statuses.len() != expected.cells().len() {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    let table = CellEmbeddingTable::from_physical_values(
        manifest_dimension,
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
        return Err(arrow_failure(ArrowIpcFailure::LogicalDigestMismatch));
    }
    Ok(table)
}

#[allow(clippy::too_many_arguments)]
fn scan_cell_embedding_table_arrow<R: Read + Seek>(
    source: R,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
    bindings: CellEmbeddingTablePhysicalBindings,
    dimension: u32,
    declared_logical_digest: marklab_project::ContentDigest,
    preflight: CellEmbeddingArrowPreflight,
    budgets: EmbeddingColumnarBudgets,
) -> Result<EmbeddingQcSummary, ColumnarError> {
    let retained = preflight
        .retained_preflight_bytes
        .checked_add(preflight.maximum_batch_decoded_bytes)
        .and_then(|value| value.checked_add(size_of::<EmbeddingQcAccumulator>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    enforce_retained_budget(retained, budgets)?;
    let mut accumulator = EmbeddingQcAccumulator::new(
        graph.expected_cells_artifact_id,
        graph.provenance_artifact_id,
        graph.row_link_logical_digest,
        dimension,
        expected.cells().len(),
    )
    .map_err(|error| FAILURES.table_construction(error))?;
    visit_cell_embedding_table_arrow(
        source,
        expected,
        row_link,
        bindings,
        dimension,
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
        return Err(arrow_failure(ArrowIpcFailure::LogicalDigestMismatch));
    }
    Ok(summary)
}

fn visit_cell_embedding_table_arrow<R, F>(
    source: R,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    bindings: CellEmbeddingTablePhysicalBindings,
    dimension: u32,
    mut visit: F,
) -> Result<(), ColumnarError>
where
    R: Read + Seek,
    F: FnMut(&marklab_data::CellId, EmbeddingStatus, &[f32]) -> Result<(), ColumnarError>,
{
    let mut reader = FileReaderBuilder::new()
        .with_max_footer_fb_depth(8)
        .with_max_footer_fb_tables(32)
        .build(source)
        .map_err(|_| arrow_failure(ArrowIpcFailure::StockDecode))?;
    if reader.schema().as_ref() != &embedding_schema(dimension, bindings)?
        || !reader.custom_metadata().is_empty()
    {
        return Err(arrow_failure(ArrowIpcFailure::StockDecode));
    }
    let mut global_row = 0_usize;
    for decoded in &mut reader {
        let batch = decoded.map_err(|_| arrow_failure(ArrowIpcFailure::StockDecode))?;
        visit_cell_embedding_batch(
            &batch,
            expected,
            row_link,
            dimension,
            FAILURES,
            &mut global_row,
            &mut visit,
        )?;
    }
    if global_row != expected.cells().len() {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    Ok(())
}

fn validate_embedding_record(
    record: &ArtifactRecord,
    observed_byte_len: u64,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    graph: VerifiedCellEmbeddingArtifactGraph,
) -> Result<u32, ColumnarError> {
    let dimension = admit_cell_embedding_record(
        record,
        observed_byte_len,
        expected,
        row_link,
        graph,
        CellEmbeddingRecordProfile {
            content_kind: "application/vnd.marklab.cell-embedding-table.v1+arrow",
            encoding_version: ENCODING_VERSION,
            schema_id: SCHEMA_ID,
            table_format: TableFormat::ArrowIpcFile,
        },
    )?;
    validate_shape(expected.cells().len(), dimension)?;
    Ok(dimension)
}
