use std::io::{Cursor, Read, Seek, SeekFrom};

use arrow::array::{Array, FixedSizeListArray, Float32Array};
use marklab_parquet::{ParquetMetaData, RowGroupMetaData};
use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    DerivedRegionEmbeddingTableCandidate, DerivedSlideEmbeddingTableCandidate, EmbeddingStatus,
    PatchEmbeddingSourceRowLink, PatchEmbeddingTable, RegionEmbeddingTable, SlideEmbeddingTable,
    VerifiedDirectPatchEmbeddingArtifactGraph, VerifiedPatchEmbeddingSupportArtifact,
    VerifiedPatchEmbeddingTableArtifact, VerifiedRegionEmbeddingTableArtifact,
    VerifiedSlideEmbeddingTableArtifact,
};

use super::{
    super::super::physical::{validated_group_range, visit_row_groups},
    super::string_column,
    preflight::{
        parquet_failure, prepare_reader, MultiscaleMatrixParquetPreflight,
        PreparedMultiscaleMatrixParquet,
    },
    profile::{schema, COLUMN_COUNT},
};
use crate::columnar::{
    admission::validate_identity,
    multiscale::{
        enforce_file_budget, enforce_retained_budget, matrix_decoded_bytes, matrix_dependencies,
        MatrixPhysicalAccumulator, MultiscaleMatrixTable,
    },
    ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
};
use crate::multiscale::physical::SpatialPhysicalEncoding;

macro_rules! typed_reader {
    ($bytes:ident, $managed:ident, $table:ty) => {
        #[doc = "Fully decode and validate borrowed canonical multiscale Parquet matrix bytes."]
        pub fn $bytes(
            bytes: &[u8],
            record: &ArtifactRecord,
            table: &$table,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<MultiscaleMatrixParquetPreflight, ColumnarError> {
            validate_bytes(bytes, record, table, budgets)
        }

        #[doc = "Fully decode one managed multiscale Parquet matrix inside one integrity envelope."]
        pub fn $managed(
            store: &LocalArtifactStore,
            record: &ArtifactRecord,
            table: &$table,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<MultiscaleMatrixParquetPreflight, VerifiedReaderError<ColumnarError>> {
            validate_from_store(store, record, table, budgets)
        }
    };
}

typed_reader!(
    validate_patch_embedding_table_parquet_bytes,
    validate_patch_embedding_table_parquet_from_store,
    PatchEmbeddingTable
);

/// Fully decode borrowed patch-matrix Parquet bytes and mint an exact direct-patch receipt.
pub fn verify_patch_embedding_table_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    table: &PatchEmbeddingTable,
    source_row_link: &PatchEmbeddingSourceRowLink,
    support: VerifiedPatchEmbeddingSupportArtifact,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchEmbeddingTableArtifact, ColumnarError> {
    let context = crate::PatchEmbeddingTableVerifyContext {
        table,
        source_row_link,
        support,
        graph,
    };
    crate::columnar::verify::<crate::Parquet, crate::PatchEmbeddingTableEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Fully decode a managed patch-matrix Parquet artifact and mint an exact direct-patch receipt.
pub fn verify_patch_embedding_table_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    table: &PatchEmbeddingTable,
    source_row_link: &PatchEmbeddingSourceRowLink,
    support: VerifiedPatchEmbeddingSupportArtifact,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchEmbeddingTableArtifact, VerifiedReaderError<ColumnarError>> {
    let context = crate::PatchEmbeddingTableVerifyContext {
        table,
        source_row_link,
        support,
        graph,
    };
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::PatchEmbeddingTableEntity>(&context)
    })
}
typed_reader!(
    validate_region_embedding_table_parquet_bytes,
    validate_region_embedding_table_parquet_from_store,
    RegionEmbeddingTable
);

/// Fully decode borrowed derived-region Parquet bytes and mint an exact finalization receipt.
pub fn verify_region_embedding_table_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    candidate: &DerivedRegionEmbeddingTableCandidate,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedRegionEmbeddingTableArtifact, ColumnarError> {
    let context = candidate;
    crate::columnar::verify::<crate::Parquet, crate::RegionEmbeddingTableEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Fully decode a managed derived-region Parquet artifact and mint an exact finalization receipt.
pub fn verify_region_embedding_table_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    candidate: &DerivedRegionEmbeddingTableCandidate,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedRegionEmbeddingTableArtifact, VerifiedReaderError<ColumnarError>> {
    let context = candidate;
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::RegionEmbeddingTableEntity>(&context)
    })
}
typed_reader!(
    validate_slide_embedding_table_parquet_bytes,
    validate_slide_embedding_table_parquet_from_store,
    SlideEmbeddingTable
);

/// Fully decode borrowed derived-slide Parquet bytes and mint an exact finalization receipt.
pub fn verify_slide_embedding_table_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    candidate: &DerivedSlideEmbeddingTableCandidate,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedSlideEmbeddingTableArtifact, ColumnarError> {
    let context = candidate;
    crate::columnar::verify::<crate::Parquet, crate::SlideEmbeddingTableEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Fully decode a managed derived-slide Parquet artifact and mint an exact finalization receipt.
pub fn verify_slide_embedding_table_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    candidate: &DerivedSlideEmbeddingTableCandidate,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedSlideEmbeddingTableArtifact, VerifiedReaderError<ColumnarError>> {
    let context = candidate;
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::SlideEmbeddingTableEntity>(&context)
    })
}

fn validate_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    table: &dyn MultiscaleMatrixTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<MultiscaleMatrixParquetPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, table)?;
    let mut source = Cursor::new(bytes);
    let prepared = prepare_reader(
        &mut source,
        encoded_len,
        marklab_project::ContentDigest::from_bytes(bytes),
        table,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    let summary = MultiscaleMatrixParquetPreflight::from_prepared(&prepared);
    decode_parquet(&mut source, table, prepared, budgets)?;
    Ok(summary)
}

fn validate_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    table: &dyn MultiscaleMatrixTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<MultiscaleMatrixParquetPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        let encoded_len = reader
            .seek(SeekFrom::End(0))
            .map_err(|_| parquet_failure(ParquetFailure::ArtifactRead))?;
        enforce_file_budget(encoded_len, budgets)?;
        validate_record(record, encoded_len, table)?;
        let prepared = prepare_reader(
            reader,
            encoded_len,
            record.content().digest(),
            table,
            budgets,
        )?;
        validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
        let summary = MultiscaleMatrixParquetPreflight::from_prepared(&prepared);
        decode_parquet(reader, table, prepared, budgets)?;
        Ok(summary)
    })
}

fn decode_parquet<R: Read + Seek + ?Sized>(
    source: &mut R,
    table: &dyn MultiscaleMatrixTable,
    prepared: PreparedMultiscaleMatrixParquet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let maximum_group_peak = maximum_group_peak(&prepared.metadata, table)?;
    let retained = prepared
        .metadata
        .memory_size()
        .checked_mul(2)
        .and_then(|value| value.checked_add(maximum_group_peak))
        .and_then(|value| value.checked_add(64 * 1024))
        .ok_or(ColumnarError::SizeOverflow)?
        .max(prepared.retained_preflight_bytes);
    enforce_retained_budget(retained, budgets)?;

    let mut accumulator = MatrixPhysicalAccumulator::new(table)?;
    let global_row = visit_row_groups(
        source,
        &prepared.metadata,
        schema(table)?,
        |group, group_start| estimate_group_peak(group, table, group_start),
        budgets,
        |batch, global_row| validate_batch(batch, table, &mut accumulator, global_row),
    )?;
    if global_row != table.row_count()
        || accumulator.finish()? != prepared.qc_summary
        || prepared.qc_summary != table.qc_summary()
    {
        return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
    }
    Ok(())
}

fn maximum_group_peak(
    metadata: &ParquetMetaData,
    table: &dyn MultiscaleMatrixTable,
) -> Result<usize, ColumnarError> {
    let mut maximum = 0_usize;
    let mut group_start = 0_usize;
    for group in metadata.row_groups() {
        maximum = maximum.max(estimate_group_peak(group, table, group_start)?);
        group_start = group_start
            .checked_add(
                usize::try_from(group.num_rows())
                    .map_err(|_| parquet_failure(ParquetFailure::StockDecode))?,
            )
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    if group_start != table.row_count() {
        return Err(parquet_failure(ParquetFailure::InvalidRowCount));
    }
    Ok(maximum)
}

fn validate_batch(
    batch: &arrow::record_batch::RecordBatch,
    table: &dyn MultiscaleMatrixTable,
    accumulator: &mut MatrixPhysicalAccumulator,
    global_row: &mut usize,
) -> Result<(), ColumnarError> {
    visit_batch(
        batch,
        table.dimension(),
        global_row,
        |index, id, status, vector| {
            let expected = table
                .row(index)
                .map_err(|_| parquet_failure(ParquetFailure::InvalidRowCount))?;
            if id != expected.id()
                || status != expected.status()
                || vector.iter().enumerate().any(|(column, value)| {
                    value.to_bits()
                        != expected
                            .vector()
                            .map_or(0.0, |values| values[column])
                            .to_bits()
                })
            {
                return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
            }
            accumulator.push(
                id,
                status,
                (status == EmbeddingStatus::Present).then_some(vector),
            )
        },
    )
}

pub(in crate::columnar::parquet) fn visit_batch(
    batch: &arrow::record_batch::RecordBatch,
    dimension: u32,
    global_row: &mut usize,
    mut visit: impl FnMut(usize, &str, EmbeddingStatus, &[f32]) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    if batch.num_columns() != COLUMN_COUNT {
        return Err(parquet_failure(ParquetFailure::StockDecode));
    }
    for column in batch.columns() {
        column
            .to_data()
            .validate_full()
            .map_err(|_| parquet_failure(ParquetFailure::StockDecode))?;
    }
    let ids = string_column(batch, 0)?;
    let embeddings = batch
        .column(1)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    let values = embeddings
        .values()
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| parquet_failure(ParquetFailure::StockDecode))?;
    let statuses = string_column(batch, 2)?;
    if ids.null_count() != 0
        || embeddings.null_count() != 0
        || values.null_count() != 0
        || statuses.null_count() != 0
        || embeddings.value_length()
            != i32::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?
    {
        return Err(parquet_failure(ParquetFailure::StockDecode));
    }
    let dimension = usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?;
    for local in 0..batch.num_rows() {
        let value_start = embeddings.value_offset_at(local);
        let value_end = value_start
            .checked_add(dimension)
            .ok_or(ColumnarError::SizeOverflow)?;
        let vector = values
            .values()
            .get(value_start..value_end)
            .ok_or_else(|| parquet_failure(ParquetFailure::InvalidCanonicalRows))?;
        let status = parse_embedding_status(statuses.value(local))?;
        if vector.iter().any(|value| {
            !value.is_finite()
                || (*value == 0.0 && value.to_bits() != 0)
                || (status != EmbeddingStatus::Present && value.to_bits() != 0)
        }) {
            return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
        }
        visit(*global_row, ids.value(local), status, vector)?;
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}

fn estimate_group_peak(
    group: &RowGroupMetaData,
    table: &dyn MultiscaleMatrixTable,
    group_start: usize,
) -> Result<usize, ColumnarError> {
    let (_, encoded) = validated_group_range(group, COLUMN_COUNT)?;
    let rows = usize::try_from(group.num_rows())
        .map_err(|_| parquet_failure(ParquetFailure::StockDecode))?;
    let group_end = group_start
        .checked_add(rows)
        .ok_or(ColumnarError::SizeOverflow)?;
    let decoded = matrix_decoded_bytes(table, group_start, group_end)?;
    encoded
        .checked_mul(2)
        .and_then(|value| value.checked_add(decoded.checked_mul(2)?))
        .and_then(|value| value.checked_add(rows.checked_mul(4)?))
        .ok_or(ColumnarError::SizeOverflow)
}

pub(in crate::columnar::parquet) fn validate_record(
    record: &ArtifactRecord,
    encoded_len: u64,
    table: &dyn MultiscaleMatrixTable,
) -> Result<(), ColumnarError> {
    let profile = table.profile();
    let row_count = u64::try_from(table.row_count()).map_err(|_| ColumnarError::SizeOverflow)?;
    if !profile.record_matches_encoding(
        record,
        SpatialPhysicalEncoding::Parquet,
        row_count,
        table.dimension(),
    ) || record.content().byte_len() != encoded_len
        || record.dependencies() != matrix_dependencies(table)?
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

fn parse_embedding_status(value: &str) -> Result<EmbeddingStatus, ColumnarError> {
    match value {
        "present" => Ok(EmbeddingStatus::Present),
        "missing_vector" => Ok(EmbeddingStatus::MissingVector),
        "extraction_failed" => Ok(EmbeddingStatus::ExtractionFailed),
        "qc_rejected" => Ok(EmbeddingStatus::QcRejected),
        _ => Err(parquet_failure(ParquetFailure::InvalidCanonicalRows)),
    }
}

fn validate_trusted_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    table: &dyn MultiscaleMatrixTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    enforce_file_budget(record.content().byte_len(), budgets)?;
    validate_record(record, record.content().byte_len(), table)?;
    let prepared = prepare_reader(
        reader,
        record.content().byte_len(),
        record.content().digest(),
        table,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    decode_parquet(reader, table, prepared, budgets)
}

pub(crate) fn verify_patch_embedding_table_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    context: &crate::PatchEmbeddingTableVerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchEmbeddingTableArtifact, ColumnarError> {
    validate_trusted_reader(reader, record, context.table, budgets)?;
    VerifiedPatchEmbeddingTableArtifact::new(
        record.id(),
        context.table,
        context.source_row_link,
        context.support,
        context.graph,
    )
}

pub(crate) fn verify_region_embedding_table_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    candidate: &&DerivedRegionEmbeddingTableCandidate,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedRegionEmbeddingTableArtifact, ColumnarError> {
    validate_trusted_reader(reader, record, candidate.table(), budgets)?;
    VerifiedRegionEmbeddingTableArtifact::new(record.id(), candidate)
}

pub(crate) fn verify_slide_embedding_table_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    candidate: &&DerivedSlideEmbeddingTableCandidate,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedSlideEmbeddingTableArtifact, ColumnarError> {
    validate_trusted_reader(reader, record, candidate.table(), budgets)?;
    VerifiedSlideEmbeddingTableArtifact::new(record.id(), candidate)
}
