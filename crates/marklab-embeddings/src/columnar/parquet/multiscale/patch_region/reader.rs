use std::io::{Cursor, Read, Seek, SeekFrom};

use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    EmbeddingColumnarBudgets, PatchRegionDeclaration, PatchRegionLink, PatchRegionRelation,
    VerifiedPatchRegionInputArtifactGraph, VerifiedPatchRegionLinkArtifact,
};

use super::{
    preflight::{
        parquet_failure, prepare_reader, PatchRegionParquetPreflight, PreparedPatchRegionParquet,
    },
    profile::schema,
};
use crate::columnar::{
    admission::validate_identity,
    logical::{visit_stock_batch, StockRow},
    multiscale::{enforce_file_budget, patch_region_dependencies, validate_spatial_record},
    parquet::columns::{decode_stock_groups, GroupPeak},
    ColumnarError, ParquetFailure,
};
use crate::multiscale::physical::{SpatialArtifactRole, SpatialPhysicalEncoding};

/// Fully decode and validate borrowed canonical Parquet patch-region-link bytes.
pub fn validate_patch_region_link_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionParquetPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, link)?;
    let mut source = Cursor::new(bytes);
    let prepared = prepare_reader(
        &mut source,
        encoded_len,
        marklab_project::ContentDigest::from_bytes(bytes),
        link,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    let summary = PatchRegionParquetPreflight::from_prepared(&prepared);
    decode_parquet(&mut source, link, prepared, budgets)?;
    Ok(summary)
}

/// Fully decode one managed Parquet patch-region link in one integrity envelope.
pub fn validate_patch_region_link_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionParquetPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        let encoded_len = reader
            .seek(SeekFrom::End(0))
            .map_err(|_| parquet_failure(ParquetFailure::ArtifactRead))?;
        enforce_file_budget(encoded_len, budgets)?;
        validate_record(record, encoded_len, link)?;
        let prepared = prepare_reader(
            reader,
            encoded_len,
            record.content().digest(),
            link,
            budgets,
        )?;
        validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
        let summary = PatchRegionParquetPreflight::from_prepared(&prepared);
        decode_parquet(reader, link, prepared, budgets)?;
        Ok(summary)
    })
}

/// Verify borrowed Parquet bytes and mint a graph-bound patch-region-link receipt.
pub fn verify_patch_region_link_parquet_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    graph: VerifiedPatchRegionInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchRegionLinkArtifact, ColumnarError> {
    let context = crate::PatchRegionVerifyContext { link, graph };
    crate::columnar::verify::<crate::Parquet, crate::PatchRegionEntity>(
        Cursor::new(bytes),
        record,
        &context,
        budgets,
    )
}

/// Verify one managed Parquet artifact and mint a graph-bound patch-region-link receipt.
pub fn verify_patch_region_link_parquet_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    graph: VerifiedPatchRegionInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchRegionLinkArtifact, VerifiedReaderError<ColumnarError>> {
    let context = crate::PatchRegionVerifyContext { link, graph };
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::Parquet, crate::PatchRegionEntity>(&context)
    })
}

fn decode_parquet<R: Read + Seek + ?Sized>(
    source: &mut R,
    link: &PatchRegionLink,
    prepared: PreparedPatchRegionParquet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let canonical = link.nonzero_relations();
    decode_stock_groups(
        source,
        canonical,
        schema(),
        prepared.metadata,
        prepared.retained_preflight_bytes,
        GroupPeak::CanonicalDecoded,
        budgets,
        |index, row| {
            parse_row(row)?;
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

/// Patch, region, relation and reduced fraction of one decoded row; the relation must name a
/// canonical fraction.
fn parse_row<'a>(
    row: &StockRow<'a, PatchRegionDeclaration>,
) -> Result<(&'a str, &'a str, PatchRegionRelation, u64, u64), ColumnarError> {
    let stock_decode = || parquet_failure(ParquetFailure::StockDecode);
    let numerator = row.unsigned(3).ok_or_else(stock_decode)?;
    let denominator = row.unsigned(4).ok_or_else(stock_decode)?;
    let relation = match row.text(2).ok_or_else(stock_decode)? {
        "fully_contained" if numerator == 1 && denominator == 1 => {
            PatchRegionRelation::FullyContained
        }
        "partial_overlap"
            if numerator > 0
                && numerator < denominator
                && crate::rational::greatest_common_divisor(numerator, denominator) == 1 =>
        {
            PatchRegionRelation::PartialOverlap
        }
        _ => return Err(parquet_failure(ParquetFailure::InvalidCanonicalRows)),
    };
    Ok((
        row.text(0).ok_or_else(stock_decode)?,
        row.text(1).ok_or_else(stock_decode)?,
        relation,
        numerator,
        denominator,
    ))
}

pub(in crate::columnar::parquet) fn visit_batch(
    batch: &arrow::record_batch::RecordBatch,
    global_row: &mut usize,
    mut visit: impl FnMut(usize, &str, &str, PatchRegionRelation, u64, u64) -> Result<(), ColumnarError>,
) -> Result<(), ColumnarError> {
    visit_stock_batch::<PatchRegionDeclaration>(
        batch,
        parquet_failure(ParquetFailure::StockDecode),
        global_row,
        |index, row| {
            let (patch, region, relation, numerator, denominator) = parse_row(row)?;
            visit(index, patch, region, relation, numerator, denominator)
        },
    )
}

pub(in crate::columnar::parquet) fn validate_record(
    record: &ArtifactRecord,
    encoded_len: u64,
    link: &PatchRegionLink,
) -> Result<(), ColumnarError> {
    validate_spatial_record(
        record,
        encoded_len,
        SpatialArtifactRole::PatchRegion,
        SpatialPhysicalEncoding::Parquet,
        link.nonzero_relation_count(),
        &patch_region_dependencies(link),
    )
}

pub(crate) fn verify_patch_region_link_parquet_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    context: &crate::PatchRegionVerifyContext<'_>,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchRegionLinkArtifact, ColumnarError> {
    enforce_file_budget(record.content().byte_len(), budgets)?;
    validate_record(record, record.content().byte_len(), context.link)?;
    let prepared = prepare_reader(
        reader,
        record.content().byte_len(),
        record.content().digest(),
        context.link,
        budgets,
    )?;
    validate_identity(prepared.content_digest, prepared.encoded_byte_len, record)?;
    decode_parquet(reader, context.link, prepared, budgets)?;
    VerifiedPatchRegionLinkArtifact::new(record.id(), context.link, context.graph)
}
