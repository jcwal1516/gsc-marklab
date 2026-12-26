use std::io::{Cursor, Read, Seek, SeekFrom};

use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    DerivedRegionEmbeddingTableCandidate, DerivedSlideEmbeddingTableCandidate, EmbeddingStatus,
    PatchEmbeddingSourceRowLink, PatchEmbeddingTable, RegionEmbeddingTable, SlideEmbeddingTable,
    VerifiedDirectPatchEmbeddingArtifactGraph, VerifiedPatchEmbeddingSupportArtifact,
    VerifiedPatchEmbeddingTableArtifact, VerifiedRegionEmbeddingTableArtifact,
    VerifiedSlideEmbeddingTableArtifact,
};

use super::{
    super::super::{memory::decode_peak, physical::visit_row_groups},
    preflight::{
        parquet_failure, prepare_reader, MultiscaleMatrixParquetPreflight,
        PreparedMultiscaleMatrixParquet,
    },
    profile::schema,
};
use crate::columnar::{
    admission::validate_identity,
    multiscale::{
        enforce_file_budget, enforce_retained_budget, validate_matrix_record,
        MatrixPhysicalAccumulator, MultiscaleMatrixTable,
    },
    stock::{is_canonical_vector, EmbeddingBatch},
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
    validate_matrix_record(record, encoded_len, SpatialPhysicalEncoding::Parquet, table)?;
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
        validate_matrix_record(record, encoded_len, SpatialPhysicalEncoding::Parquet, table)?;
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
    let schema = schema(table)?;
    let retained =
        decode_peak(&prepared.metadata, &schema, 0)?.max(prepared.retained_preflight_bytes);
    enforce_retained_budget(retained, budgets)?;

    let mut accumulator = MatrixPhysicalAccumulator::new(table)?;
    let global_row = visit_row_groups(
        source,
        &prepared.metadata,
        schema,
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
    let rows = EmbeddingBatch::new(
        batch,
        dimension,
        parquet_failure(ParquetFailure::StockDecode),
    )?;
    for local in 0..batch.num_rows() {
        let vector = rows
            .vector(local)?
            .ok_or_else(|| parquet_failure(ParquetFailure::InvalidCanonicalRows))?;
        let status = EmbeddingStatus::from_wire_name(rows.statuses.value(local))
            .ok_or_else(|| parquet_failure(ParquetFailure::InvalidCanonicalRows))?;
        if !is_canonical_vector(status, vector) {
            return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
        }
        visit(*global_row, rows.ids.value(local), status, vector)?;
        *global_row = global_row
            .checked_add(1)
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok(())
}

fn validate_trusted_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    table: &dyn MultiscaleMatrixTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    enforce_file_budget(record.content().byte_len(), budgets)?;
    validate_matrix_record(
        record,
        record.content().byte_len(),
        SpatialPhysicalEncoding::Parquet,
        table,
    )?;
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
