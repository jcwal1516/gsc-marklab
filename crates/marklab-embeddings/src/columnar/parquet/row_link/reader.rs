use std::io::{Cursor, Read, Seek};

use arrow::array::{Array, StringArray, UInt64Array};
use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    multiscale::physical::SpatialPhysicalEncoding, CellEmbeddingRowLink, ExpectedCellSet,
    VerifiedCellEmbeddingRowLinkArtifact,
};

use super::{
    super::columns::{decode_row_groups, row_group_peak},
    preflight::{
        prepare_cell_embedding_row_link_parquet_reader, PreparedCellEmbeddingRowLinkParquet,
    },
    profile::row_link_schema,
};
use crate::columnar::{
    admission::validate_identity, driver::validate_row_link_record, enforce_file_budget,
    logical::validate_stock_columns, ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
};

const PARQUET: SpatialPhysicalEncoding = SpatialPhysicalEncoding::Parquet;

/// Fully decode and validate borrowed canonical row-link Parquet bytes.
pub fn validate_cell_embedding_row_link_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<super::CellEmbeddingRowLinkParquetPreflight, ColumnarError> {
    let encoded_byte_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_byte_len, budgets)?;
    validate_row_link_record(record, encoded_byte_len, row_link, PARQUET)?;
    let mut source = Cursor::new(bytes);
    let prepared = prepare_cell_embedding_row_link_parquet_reader(
        &mut source,
        encoded_byte_len,
        marklab_project::ContentDigest::from_bytes(bytes),
        expected,
        row_link,
        budgets,
    )?;
    validate_prepared_identity(&prepared, record)?;
    decode_row_link_parquet(&mut source, row_link, prepared, budgets)
}

/// Fully decode a managed row link through one pre/post-verified store descriptor.
pub fn validate_cell_embedding_row_link_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<super::CellEmbeddingRowLinkParquetPreflight, VerifiedReaderError<ColumnarError>> {
    let encoded_byte_len = record.content().byte_len();
    enforce_file_budget(encoded_byte_len, budgets).map_err(VerifiedReaderError::Callback)?;
    validate_row_link_record(record, encoded_byte_len, row_link, PARQUET)
        .map_err(VerifiedReaderError::Callback)?;
    store.with_verified_reader(record, |reader| {
        let prepared = prepare_cell_embedding_row_link_parquet_reader(
            reader,
            encoded_byte_len,
            record.content().digest(),
            expected,
            row_link,
            budgets,
        )?;
        validate_prepared_identity(&prepared, record)?;
        decode_row_link_parquet(reader, row_link, prepared, budgets)
    })
}

/// Fully verify borrowed Parquet row-link bytes and return an exact artifact-bound receipt.
pub fn verify_cell_embedding_row_link_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellEmbeddingRowLinkArtifact, ColumnarError> {
    let context = crate::CellEmbeddingRowLinkVerifyContext { expected, row_link };
    crate::columnar::verify::<crate::Parquet, crate::CellEmbeddingRowLinkEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Fully verify a managed Parquet row link and return an exact artifact-bound receipt.
pub fn verify_cell_embedding_row_link_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedCellSet,
    row_link: &CellEmbeddingRowLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellEmbeddingRowLinkArtifact, VerifiedReaderError<ColumnarError>> {
    let context = crate::CellEmbeddingRowLinkVerifyContext { expected, row_link };
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::CellEmbeddingRowLinkEntity>(&context)
    })
}

fn validate_prepared_identity(
    prepared: &PreparedCellEmbeddingRowLinkParquet,
    record: &ArtifactRecord,
) -> Result<(), ColumnarError> {
    validate_identity(
        prepared.summary.content_digest(),
        prepared.summary.encoded_byte_len(),
        record,
    )
}

fn decode_row_link_parquet<R: Read + Seek + ?Sized>(
    source: &mut R,
    row_link: &CellEmbeddingRowLink,
    prepared: PreparedCellEmbeddingRowLinkParquet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<super::CellEmbeddingRowLinkParquetPreflight, ColumnarError> {
    let PreparedCellEmbeddingRowLinkParquet { summary, metadata } = prepared;
    decode_row_groups(
        source,
        row_link_schema(),
        metadata,
        summary.retained_preflight_bytes,
        row_link.entries().len(),
        |group, _| {
            // The decoder holds the encoded group, two eight-byte columns and the cell-ID offsets.
            row_group_peak(group, 3, |rows, encoded| {
                encoded
                    .checked_add(
                        rows.checked_mul(size_of::<u64>() * 2)
                            .ok_or(ColumnarError::SizeOverflow)?,
                    )
                    .and_then(|value| value.checked_add((rows + 1).checked_mul(size_of::<i32>())?))
                    .ok_or(ColumnarError::SizeOverflow)
            })
        },
        budgets,
        |batch, global_row| validate_batch(batch, row_link, global_row),
    )?;
    Ok(summary)
}

fn validate_batch(
    batch: &arrow::record_batch::RecordBatch,
    row_link: &CellEmbeddingRowLink,
    global_row: &mut usize,
) -> Result<(), ColumnarError> {
    visit_batch(
        batch,
        global_row,
        |index, id, source_cell, source_embedding| {
            let entry = row_link
                .entries()
                .get(index)
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidRowCount))?;
            if id != entry.cell_id().as_str() {
                return Err(parquet_failure(ParquetFailure::InvalidCellOrder));
            }
            if source_cell != entry.source_cell_row() {
                return Err(parquet_failure(ParquetFailure::InvalidComponent));
            }
            if source_embedding != entry.source_embedding_row() {
                return Err(parquet_failure(ParquetFailure::InvalidStatus));
            }
            Ok(())
        },
    )
}

pub(in crate::columnar::parquet) fn visit_batch(
    batch: &arrow::record_batch::RecordBatch,
    global_row: &mut usize,
    mut visit: impl FnMut(usize, &str, u64, Option<u64>) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    validate_stock_columns(batch, 3, parquet_failure(ParquetFailure::StockDecode))?;
    let cells = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    let source_cells = batch
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    let source_embeddings = batch
        .column(2)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    if cells.null_count() != 0 || source_cells.null_count() != 0 {
        return Err(parquet_failure(ParquetFailure::StockDecode));
    }
    for local_row in 0..batch.num_rows() {
        visit(
            *global_row,
            cells.value(local_row),
            source_cells.value(local_row),
            (!source_embeddings.is_null(local_row)).then(|| source_embeddings.value(local_row)),
        )?;
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}

fn parquet_failure(reason: ParquetFailure) -> ColumnarError {
    ColumnarError::Parquet { reason }
}

pub(crate) fn verify_cell_embedding_row_link_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    context: &crate::CellEmbeddingRowLinkVerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedCellEmbeddingRowLinkArtifact, ColumnarError> {
    validate_row_link_record(
        record,
        record.content().byte_len(),
        context.row_link,
        PARQUET,
    )?;
    let prepared = prepare_cell_embedding_row_link_parquet_reader(
        reader,
        record.content().byte_len(),
        record.content().digest(),
        context.expected,
        context.row_link,
        budgets,
    )?;
    validate_prepared_identity(&prepared, record)?;
    decode_row_link_parquet(reader, context.row_link, prepared, budgets)?;
    Ok(VerifiedCellEmbeddingRowLinkArtifact::new(
        record.id(),
        context.row_link,
    ))
}
