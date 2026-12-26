use std::io::{Cursor, Read, Seek};

use arrow::array::{Array, StringArray, UInt64Array};
use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    columnar::{
        admission::validate_identity,
        arrow::columns::{decode_stock_batches, decode_stock_rows, STOCK_RESERVE_BYTES},
        logical::{validate_stock_columns, LogicalRow},
        multiscale::{enforce_file_budget, CellPatchTable},
        stock::typed_column,
        ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
    },
    multiscale::physical::SpatialPhysicalEncoding,
    CellPatchAssignmentMode, CellPatchEdge, CellPatchLink, VerifiedCellPatchAssignmentArtifact,
    VerifiedCellPatchEdgeArtifact, VerifiedCellPatchInputArtifactGraph,
};

use super::{
    preflight::{
        preflight_cell_patch_assignment_table_arrow_bytes,
        preflight_cell_patch_edge_table_arrow_bytes, preflight_reader,
        CellPatchAssignmentArrowPreflight, CellPatchEdgeArrowPreflight, CommonArrowPreflight,
    },
    profile::{arrow_failure, expected_schema},
};

pub fn validate_cell_patch_assignment_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentArrowPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    CellPatchTable::Assignment.validate_record(
        record,
        encoded_len,
        SpatialPhysicalEncoding::Arrow,
        link,
    )?;
    let preflight = preflight_cell_patch_assignment_table_arrow_bytes(bytes, link, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_arrow(
        Cursor::new(bytes),
        CellPatchTable::Assignment,
        link,
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

pub fn validate_cell_patch_edge_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeArrowPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    CellPatchTable::Edge.validate_record(
        record,
        encoded_len,
        SpatialPhysicalEncoding::Arrow,
        link,
    )?;
    let preflight = preflight_cell_patch_edge_table_arrow_bytes(bytes, link, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_arrow(
        Cursor::new(bytes),
        CellPatchTable::Edge,
        link,
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

pub fn validate_cell_patch_assignment_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_managed(reader, record, CellPatchTable::Assignment, link, budgets)
            .map(CellPatchAssignmentArrowPreflight::from_common)
    })
}

pub fn validate_cell_patch_edge_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_managed(reader, record, CellPatchTable::Edge, link, budgets)
            .map(CellPatchEdgeArrowPreflight::from_common)
    })
}

pub fn verify_cell_patch_assignment_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchAssignmentArtifact, ColumnarError> {
    crate::columnar::verify::<crate::columnar::ArrowIpc, crate::columnar::CellPatchAssignmentEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::CellPatchVerifyContext { link, graph },
        budgets,
    )
}

pub fn verify_cell_patch_assignment_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchAssignmentArtifact, VerifiedReaderError<ColumnarError>> {
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::columnar::ArrowIpc, crate::columnar::CellPatchAssignmentEntity>(
            &crate::columnar::CellPatchVerifyContext { link, graph },
        )
    })
}

pub fn verify_cell_patch_edge_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchEdgeArtifact, ColumnarError> {
    crate::columnar::verify::<crate::columnar::ArrowIpc, crate::columnar::CellPatchEdgeEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::CellPatchVerifyContext { link, graph },
        budgets,
    )
}

pub fn verify_cell_patch_edge_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    graph: VerifiedCellPatchInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellPatchEdgeArtifact, VerifiedReaderError<ColumnarError>> {
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::columnar::ArrowIpc, crate::columnar::CellPatchEdgeEntity>(
            &crate::columnar::CellPatchVerifyContext { link, graph },
        )
    })
}

pub(crate) fn validate_managed<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    profile: CellPatchTable,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonArrowPreflight, ColumnarError> {
    let encoded_len = reader
        .seek(std::io::SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_len, budgets)?;
    profile.validate_record(record, encoded_len, SpatialPhysicalEncoding::Arrow, link)?;
    let common = preflight_reader(reader, record.content().digest(), profile, link, budgets)?;
    validate_identity(common.content_digest, common.encoded_byte_len, record)?;
    decode_arrow(
        reader,
        profile,
        link,
        common.retained_preflight_bytes,
        common.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(common)
}

fn decode_arrow<R: Read + Seek>(
    source: R,
    profile: CellPatchTable,
    link: &CellPatchLink,
    retained_preflight_bytes: usize,
    maximum_batch_decoded_bytes: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let schema = || expected_schema(profile, link);
    match profile {
        CellPatchTable::Assignment => decode_stock_rows(
            source,
            link.assignments(),
            schema,
            retained_preflight_bytes,
            maximum_batch_decoded_bytes,
            budgets,
        ),
        CellPatchTable::Edge => decode_stock_batches(
            source,
            schema,
            retained_preflight_bytes,
            maximum_batch_decoded_bytes,
            STOCK_RESERVE_BYTES,
            link.edge_count(),
            budgets,
            |batch, global_row| {
                validate_stock_columns(
                    batch,
                    CellPatchEdge::COLUMNS.len(),
                    arrow_failure(ArrowIpcFailure::StockDecode),
                )?;
                decode_edge_batch(batch, link, global_row)
            },
        ),
    }
}

fn decode_edge_batch(
    batch: &arrow::record_batch::RecordBatch,
    link: &CellPatchLink,
    global_row: &mut usize,
) -> Result<(), ColumnarError> {
    let assignment_rows =
        typed_column::<UInt64Array>(batch, 0, arrow_failure(ArrowIpcFailure::StockDecode))?;
    let patches =
        typed_column::<StringArray>(batch, 1, arrow_failure(ArrowIpcFailure::StockDecode))?;
    let numerators =
        typed_column::<UInt64Array>(batch, 2, arrow_failure(ArrowIpcFailure::StockDecode))?;
    let denominators =
        typed_column::<UInt64Array>(batch, 3, arrow_failure(ArrowIpcFailure::StockDecode))?;
    if assignment_rows.null_count() != 0 || patches.null_count() != 0 {
        return Err(arrow_failure(ArrowIpcFailure::StockDecode));
    }
    let expected_nulls = match link.mode() {
        CellPatchAssignmentMode::ContainedShared => batch.num_rows(),
        CellPatchAssignmentMode::DeclaredWeightedInterpolation => 0,
    };
    if numerators.null_count() != expected_nulls || denominators.null_count() != expected_nulls {
        return Err(arrow_failure(ArrowIpcFailure::StockDecode));
    }
    for local in 0..batch.num_rows() {
        let row = link
            .edges()
            .get(*global_row)
            .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidRowCount))?;
        let numerator = row.weight().map_or(0, |weight| weight.numerator());
        let denominator = row.weight().map_or(0, |weight| weight.denominator());
        if assignment_rows.value(local) != row.assignment_row()
            || patches.value(local) != row.patch_id().as_str()
            || numerators.value(local) != numerator
            || denominators.value(local) != denominator
            || numerators.is_null(local) != row.weight().is_none()
            || denominators.is_null(local) != row.weight().is_none()
        {
            return Err(arrow_failure(ArrowIpcFailure::InvalidCanonicalRows));
        }
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}
