use std::io::{Cursor, Read, Seek, SeekFrom};

use arrow::datatypes::Schema;
use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    ExpectedPatchSet, PatchEmbeddingContext, PatchFootprint, PatchFootprintSet, PatchOverlapEdge,
    PatchOverlapGraph, VerifiedDirectPatchEmbeddingArtifactGraph, VerifiedPatchFootprintArtifact,
    VerifiedPatchOverlapArtifact,
};

use super::{
    preflight::{
        parquet_failure, prepare_reader, CommonParquetPreflight, PatchFootprintParquetPreflight,
        PatchOverlapParquetPreflight,
    },
    profile::{footprint_schema, overlap_schema, SpatialParquetProfile},
};
use crate::{
    columnar::{
        admission::validate_identity,
        logical::{visit_stock_batch, LogicalRow},
        multiscale::{
            enforce_file_budget, footprint_dependencies, overlap_dependencies,
            validate_spatial_record,
        },
        parquet::columns::{decode_stock_groups, GroupPeak},
        ColumnarError, EmbeddingColumnarBudgets, ParquetFailure,
    },
    multiscale::physical::{SpatialArtifactRole, SpatialPhysicalEncoding},
};

/// Fully decode and validate borrowed canonical footprint Parquet bytes.
pub fn validate_patch_footprint_set_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchFootprintParquetPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    validate_spatial_record(
        record,
        encoded,
        SpatialArtifactRole::Footprint,
        SpatialPhysicalEncoding::Parquet,
        footprints.row_count(),
        &footprint_dependencies(footprints),
    )?;
    let prepared = prepare_reader(
        &mut Cursor::new(bytes),
        encoded,
        marklab_project::ContentDigest::from_bytes(bytes),
        SpatialParquetProfile::Footprint,
        expected,
        context,
        footprints,
        None,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    let summary = PatchFootprintParquetPreflight::from_common(&prepared);
    decode_parquet(
        &mut Cursor::new(bytes),
        SpatialParquetProfile::Footprint,
        footprints,
        None,
        prepared,
        budgets,
    )?;
    Ok(summary)
}

/// Fully decode and validate borrowed canonical overlap Parquet bytes.
pub fn validate_patch_overlap_graph_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchOverlapParquetPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    validate_spatial_record(
        record,
        encoded,
        SpatialArtifactRole::Overlap,
        SpatialPhysicalEncoding::Parquet,
        overlap.edge_count(),
        &overlap_dependencies(footprints, overlap),
    )?;
    let prepared = prepare_reader(
        &mut Cursor::new(bytes),
        encoded,
        marklab_project::ContentDigest::from_bytes(bytes),
        SpatialParquetProfile::Overlap,
        expected,
        context,
        footprints,
        Some(overlap),
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    let summary = PatchOverlapParquetPreflight::from_common(&prepared);
    decode_parquet(
        &mut Cursor::new(bytes),
        SpatialParquetProfile::Overlap,
        footprints,
        Some(overlap),
        prepared,
        budgets,
    )?;
    Ok(summary)
}

/// Fully decode a managed footprint Parquet artifact inside one integrity envelope.
pub fn validate_patch_footprint_set_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchFootprintParquetPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        let encoded = reader
            .seek(SeekFrom::End(0))
            .map_err(|_| parquet_failure(ParquetFailure::ArtifactRead))?;
        enforce_file_budget(encoded, budgets)?;
        validate_spatial_record(
            record,
            encoded,
            SpatialArtifactRole::Footprint,
            SpatialPhysicalEncoding::Parquet,
            footprints.row_count(),
            &footprint_dependencies(footprints),
        )?;
        let prepared = prepare_reader(
            reader,
            encoded,
            record.content().digest(),
            SpatialParquetProfile::Footprint,
            expected,
            context,
            footprints,
            None,
            budgets,
        )?;
        validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
        let summary = PatchFootprintParquetPreflight::from_common(&prepared);
        decode_parquet(
            reader,
            SpatialParquetProfile::Footprint,
            footprints,
            None,
            prepared,
            budgets,
        )?;
        Ok(summary)
    })
}

/// Fully decode a managed overlap Parquet artifact inside one integrity envelope.
pub fn validate_patch_overlap_graph_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchOverlapParquetPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        let encoded = reader
            .seek(SeekFrom::End(0))
            .map_err(|_| parquet_failure(ParquetFailure::ArtifactRead))?;
        enforce_file_budget(encoded, budgets)?;
        validate_spatial_record(
            record,
            encoded,
            SpatialArtifactRole::Overlap,
            SpatialPhysicalEncoding::Parquet,
            overlap.edge_count(),
            &overlap_dependencies(footprints, overlap),
        )?;
        let prepared = prepare_reader(
            reader,
            encoded,
            record.content().digest(),
            SpatialParquetProfile::Overlap,
            expected,
            context,
            footprints,
            Some(overlap),
            budgets,
        )?;
        validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
        let summary = PatchOverlapParquetPreflight::from_common(&prepared);
        decode_parquet(
            reader,
            SpatialParquetProfile::Overlap,
            footprints,
            Some(overlap),
            prepared,
            budgets,
        )?;
        Ok(summary)
    })
}

/// Verify borrowed footprint Parquet bytes and mint a graph-bound runtime receipt.
pub fn verify_patch_footprint_set_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchFootprintArtifact, ColumnarError> {
    let context = crate::PatchFootprintVerifyContext {
        values: crate::PatchFootprintWriteContext {
            expected,
            context,
            footprints,
        },
        graph,
    };
    crate::columnar::verify::<crate::Parquet, crate::PatchFootprintEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Verify a managed footprint Parquet artifact and mint a graph-bound runtime receipt.
pub fn verify_patch_footprint_set_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchFootprintArtifact, VerifiedReaderError<ColumnarError>> {
    let context = crate::PatchFootprintVerifyContext {
        values: crate::PatchFootprintWriteContext {
            expected,
            context,
            footprints,
        },
        graph,
    };
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::PatchFootprintEntity>(&context)
    })
}

/// Verify borrowed overlap Parquet bytes and mint a footprint- and graph-bound receipt.
#[allow(clippy::too_many_arguments)]
pub fn verify_patch_overlap_graph_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    verified_footprints: VerifiedPatchFootprintArtifact,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchOverlapArtifact, ColumnarError> {
    let context = crate::PatchOverlapVerifyContext {
        values: crate::PatchOverlapWriteContext {
            expected,
            context,
            footprints,
            overlap,
        },
        verified_footprints,
        graph,
    };
    crate::columnar::verify::<crate::Parquet, crate::PatchOverlapEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Verify a managed overlap Parquet artifact and mint a footprint- and graph-bound receipt.
#[allow(clippy::too_many_arguments)]
pub fn verify_patch_overlap_graph_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    verified_footprints: VerifiedPatchFootprintArtifact,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchOverlapArtifact, VerifiedReaderError<ColumnarError>> {
    let context = crate::PatchOverlapVerifyContext {
        values: crate::PatchOverlapWriteContext {
            expected,
            context,
            footprints,
            overlap,
        },
        verified_footprints,
        graph,
    };
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::PatchOverlapEntity>(&context)
    })
}

fn decode_parquet<R: Read + Seek + ?Sized>(
    source: &mut R,
    profile: SpatialParquetProfile,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
    prepared: CommonParquetPreflight,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    match profile {
        SpatialParquetProfile::Footprint => decode_rows(
            source,
            footprints.footprints(),
            footprint_schema(),
            prepared,
            budgets,
        ),
        SpatialParquetProfile::Overlap => decode_rows(
            source,
            overlap
                .ok_or(ColumnarError::ArtifactBindingMismatch)?
                .edges(),
            overlap_schema(),
            prepared,
            budgets,
        ),
    }
}

/// Re-read every preflighted row group with the stock decoder and require the canonical rows.
fn decode_rows<R: LogicalRow, S: Read + Seek + ?Sized>(
    source: &mut S,
    canonical: &[R],
    schema: Schema,
    prepared: CommonParquetPreflight,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    decode_stock_groups(
        source,
        canonical,
        schema,
        prepared.metadata,
        prepared.retained_preflight_bytes,
        GroupPeak::EncodedOutput,
        budgets,
        |index, row| {
            let expected = canonical
                .get(index)
                .ok_or_else(|| parquet_failure(ParquetFailure::InvalidRowCount))?;
            if !row.matches(expected) {
                return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows));
            }
            Ok(())
        },
    )
}

/// Visit each stock-decoded footprint row as its patch ID and origin.
pub(in crate::columnar::parquet) fn visit_footprint_batch(
    batch: &arrow::record_batch::RecordBatch,
    global_row: &mut usize,
    mut visit: impl FnMut(usize, &str, [i64; 2]) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let stock_decode = || parquet_failure(ParquetFailure::StockDecode);
    visit_stock_batch::<PatchFootprint>(batch, stock_decode(), global_row, |index, row| {
        let origin = [
            row.signed(1).ok_or_else(stock_decode)?,
            row.signed(2).ok_or_else(stock_decode)?,
        ];
        visit(index, row.text(0).ok_or_else(stock_decode)?, origin)
    })
}

/// Visit each stock-decoded overlap row as its left and right patch IDs.
pub(in crate::columnar::parquet) fn visit_overlap_batch(
    batch: &arrow::record_batch::RecordBatch,
    global_row: &mut usize,
    mut visit: impl FnMut(usize, &str, &str) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    let stock_decode = || parquet_failure(ParquetFailure::StockDecode);
    visit_stock_batch::<PatchOverlapEdge>(batch, stock_decode(), global_row, |index, row| {
        visit(
            index,
            row.text(0).ok_or_else(stock_decode)?,
            row.text(1).ok_or_else(stock_decode)?,
        )
    })
}

pub(crate) fn verify_patch_footprint_set_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    context: &crate::PatchFootprintVerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchFootprintArtifact, ColumnarError> {
    let values = &context.values;
    validate_spatial_record(
        record,
        record.content().byte_len(),
        SpatialArtifactRole::Footprint,
        SpatialPhysicalEncoding::Parquet,
        values.footprints.row_count(),
        &footprint_dependencies(values.footprints),
    )?;
    let prepared = prepare_reader(
        reader,
        record.content().byte_len(),
        record.content().digest(),
        SpatialParquetProfile::Footprint,
        values.expected,
        values.context,
        values.footprints,
        None,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    decode_parquet(
        reader,
        SpatialParquetProfile::Footprint,
        values.footprints,
        None,
        prepared,
        budgets,
    )?;
    VerifiedPatchFootprintArtifact::new(
        record.id(),
        values.context,
        values.footprints,
        context.graph,
    )
}

pub(crate) fn verify_patch_overlap_graph_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    context: &crate::PatchOverlapVerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchOverlapArtifact, ColumnarError> {
    let values = &context.values;
    validate_spatial_record(
        record,
        record.content().byte_len(),
        SpatialArtifactRole::Overlap,
        SpatialPhysicalEncoding::Parquet,
        values.overlap.edge_count(),
        &overlap_dependencies(values.footprints, values.overlap),
    )?;
    let prepared = prepare_reader(
        reader,
        record.content().byte_len(),
        record.content().digest(),
        SpatialParquetProfile::Overlap,
        values.expected,
        values.context,
        values.footprints,
        Some(values.overlap),
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    decode_parquet(
        reader,
        SpatialParquetProfile::Overlap,
        values.footprints,
        Some(values.overlap),
        prepared,
        budgets,
    )?;
    VerifiedPatchOverlapArtifact::new(
        record.id(),
        values.footprints,
        values.overlap,
        context.verified_footprints,
        context.graph,
    )
}
