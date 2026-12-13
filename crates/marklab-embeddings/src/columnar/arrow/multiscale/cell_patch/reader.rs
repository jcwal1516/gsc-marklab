use std::io::{Cursor, Read, Seek};

use arrow::array::Array;
use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    columnar::{
        admission::validate_identity,
        arrow::columns::{decode_stock_batches, decode_stock_rows, STOCK_RESERVE_BYTES},
        logical::{validate_stock_columns, LogicalRow},
        multiscale::{cell_patch_dependencies, enforce_file_budget},
        ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
    },
    multiscale::physical::{record_matches_encoding, SpatialPhysicalEncoding},
    CellPatchAssignmentMode, CellPatchEdge, CellPatchLink, VerifiedCellPatchAssignmentArtifact,
    VerifiedCellPatchEdgeArtifact, VerifiedCellPatchInputArtifactGraph,
};

use super::{
    super::{string_column, u64_column},
    preflight::{
        preflight_cell_patch_assignment_table_arrow_bytes,
        preflight_cell_patch_edge_table_arrow_bytes, preflight_reader,
        CellPatchAssignmentArrowPreflight, CellPatchEdgeArrowPreflight, CommonArrowPreflight,
    },
    profile::{arrow_failure, expected_schema, CellPatchArrowProfile},
};

/// Fully decode and validate borrowed canonical cell-patch assignment Arrow bytes.
pub fn validate_cell_patch_assignment_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentArrowPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, CellPatchArrowProfile::Assignment, link)?;
    let preflight = preflight_cell_patch_assignment_table_arrow_bytes(bytes, link, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_arrow(
        Cursor::new(bytes),
        CellPatchArrowProfile::Assignment,
        link,
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

/// Fully decode and validate borrowed canonical cell-patch edge Arrow bytes.
pub fn validate_cell_patch_edge_table_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeArrowPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, CellPatchArrowProfile::Edge, link)?;
    let preflight = preflight_cell_patch_edge_table_arrow_bytes(bytes, link, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_arrow(
        Cursor::new(bytes),
        CellPatchArrowProfile::Edge,
        link,
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

/// Fully decode one managed cell-patch assignment Arrow artifact inside one integrity envelope.
pub fn validate_cell_patch_assignment_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_managed(
            reader,
            record,
            CellPatchArrowProfile::Assignment,
            link,
            budgets,
        )
        .map(CellPatchAssignmentArrowPreflight::from_common)
    })
}

/// Fully decode one managed cell-patch edge Arrow artifact inside one integrity envelope.
pub fn validate_cell_patch_edge_table_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_managed(reader, record, CellPatchArrowProfile::Edge, link, budgets)
            .map(CellPatchEdgeArrowPreflight::from_common)
    })
}

/// Verify borrowed assignment Arrow bytes and mint a graph-bound runtime receipt.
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

/// Verify a managed assignment Arrow artifact and mint a graph-bound runtime receipt.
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

/// Verify borrowed edge Arrow bytes and mint a graph-bound runtime receipt.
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

/// Verify a managed edge Arrow artifact and mint a graph-bound runtime receipt.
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
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonArrowPreflight, ColumnarError> {
    let encoded_len = reader
        .seek(std::io::SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, profile, link)?;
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
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
    retained_preflight_bytes: usize,
    maximum_batch_decoded_bytes: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let schema = || expected_schema(profile, link);
    match profile {
        CellPatchArrowProfile::Assignment => decode_stock_rows(
            source,
            link.assignments(),
            schema,
            retained_preflight_bytes,
            maximum_batch_decoded_bytes,
            budgets,
        ),
        CellPatchArrowProfile::Edge => decode_stock_batches(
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
    let assignment_rows = u64_column(batch, 0)?;
    let patches = string_column(batch, 1)?;
    let numerators = u64_column(batch, 2)?;
    let denominators = u64_column(batch, 3)?;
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

fn validate_record(
    record: &ArtifactRecord,
    encoded_len: u64,
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
) -> Result<(), ColumnarError> {
    let row_count =
        u64::try_from(profile.row_count(link)).map_err(|_| ColumnarError::SizeOverflow)?;
    if !record_matches_encoding(
        record,
        profile.role(),
        SpatialPhysicalEncoding::Arrow,
        row_count,
    ) || record.dependencies() != cell_patch_dependencies(link)
        || record.content().byte_len() != encoded_len
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}
