use std::io::{Cursor, Read, Seek};

use arrow::array::{Array, StringArray, UInt64Array};
use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    columnar::{
        admission::validate_identity, arrow::columns::decode_stock_batches,
        driver::validate_row_link_record, enforce_file_budget, logical::validate_stock_columns,
    },
    multiscale::physical::SpatialPhysicalEncoding,
    CellEmbeddingRowLink, ExpectedCellSet, VerifiedCellEmbeddingRowLinkArtifact,
};

const ARROW: SpatialPhysicalEncoding = SpatialPhysicalEncoding::Arrow;

use super::{
    super::{
        super::super::{ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets},
        profile::arrow_failure,
    },
    preflight::{
        preflight_cell_embedding_row_link_arrow_bytes,
        preflight_cell_embedding_row_link_arrow_reader, CellEmbeddingRowLinkArrowPreflight,
    },
    profile::row_link_schema,
};

/// Fully decode and validate borrowed canonical Arrow row-link bytes.
pub fn validate_cell_embedding_row_link_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingRowLinkArrowPreflight, ColumnarError> {
    let encoded_byte_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_byte_len, budgets)?;
    validate_row_link_record(record, encoded_byte_len, row_link, ARROW)?;
    let preflight =
        preflight_cell_embedding_row_link_arrow_bytes(bytes, expected, row_link, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_row_link_arrow(Cursor::new(bytes), row_link, preflight, budgets)
}

/// Fully decode a managed row link through one pre/post-verified store descriptor.
pub fn validate_cell_embedding_row_link_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingRowLinkArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_cell_embedding_row_link_arrow_reader(reader, record, expected, row_link, budgets)
    })
}

pub(crate) fn validate_cell_embedding_row_link_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingRowLinkArrowPreflight, ColumnarError> {
    let encoded_byte_len = record.content().byte_len();
    enforce_file_budget(encoded_byte_len, budgets)?;
    validate_row_link_record(record, encoded_byte_len, row_link, ARROW)?;

    let preflight = preflight_cell_embedding_row_link_arrow_reader(
        reader,
        record.content().digest(),
        expected,
        row_link,
        budgets,
    )?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_row_link_arrow(reader, row_link, preflight, budgets)
}

/// Fully verify borrowed Arrow row-link bytes and return an exact artifact-bound receipt.
pub fn verify_cell_embedding_row_link_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellEmbeddingRowLinkArtifact, ColumnarError> {
    crate::columnar::verify::<crate::columnar::ArrowIpc, crate::columnar::CellEmbeddingRowLinkEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::CellEmbeddingRowLinkVerifyContext { expected, row_link },
        budgets,
    )
}

/// Fully verify a managed Arrow row link and return an exact artifact-bound receipt.
pub fn verify_cell_embedding_row_link_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellEmbeddingRowLinkArtifact, VerifiedReaderError<ColumnarError>> {
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::columnar::ArrowIpc, crate::columnar::CellEmbeddingRowLinkEntity>(
            &crate::columnar::CellEmbeddingRowLinkVerifyContext { expected, row_link },
        )
    })
}

fn decode_row_link_arrow<R: Read + Seek>(
    source: R,
    row_link: &CellEmbeddingRowLink,
    preflight: CellEmbeddingRowLinkArrowPreflight,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingRowLinkArrowPreflight, ColumnarError> {
    let stock_decode = || arrow_failure(ArrowIpcFailure::StockDecode);
    // The frozen profile reserves nothing beyond the preflight and the largest batch.
    decode_stock_batches(
        source,
        || row_link_schema(row_link),
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        0,
        row_link.entries().len(),
        budgets,
        |batch, global_row| {
            validate_stock_columns(batch, 3, stock_decode())?;
            let cells = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(stock_decode)?;
            let source_cells = batch
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(stock_decode)?;
            let source_embeddings = batch
                .column(2)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(stock_decode)?;
            if cells.null_count() != 0 || source_cells.null_count() != 0 {
                return Err(stock_decode());
            }
            for local_row in 0..batch.num_rows() {
                let entry = row_link
                    .entries()
                    .get(*global_row)
                    .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidRowCount))?;
                if cells.value(local_row) != entry.cell_id().as_str() {
                    return Err(arrow_failure(ArrowIpcFailure::InvalidCellOrder));
                }
                if source_cells.value(local_row) != entry.source_cell_row() {
                    return Err(arrow_failure(ArrowIpcFailure::InvalidComponent));
                }
                match entry.source_embedding_row() {
                    Some(expected_row)
                        if !source_embeddings.is_null(local_row)
                            && source_embeddings.value(local_row) == expected_row => {}
                    None if source_embeddings.is_null(local_row) => {}
                    _ => return Err(arrow_failure(ArrowIpcFailure::InvalidStatus)),
                }
                *global_row = global_row
                    .checked_add(1)
                    .ok_or(ColumnarError::SizeOverflow)?;
            }
            Ok(())
        },
    )?;
    Ok(preflight)
}
