use std::io::{Cursor, Read, Seek};

use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    columnar::{
        admission::validate_identity,
        arrow::columns::decode_stock_rows,
        multiscale::{enforce_file_budget, patch_region_dependencies, validate_spatial_record},
        ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
    },
    multiscale::physical::SpatialPhysicalEncoding,
    PatchRegionLink, VerifiedPatchRegionInputArtifactGraph, VerifiedPatchRegionLinkArtifact,
};

use super::{
    preflight::{
        preflight_patch_region_link_arrow_bytes, preflight_reader, PatchRegionArrowPreflight,
    },
    profile::{arrow_failure, role, schema},
};

/// Fully decode and validate borrowed canonical patch-region Arrow bytes.
pub fn validate_patch_region_link_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionArrowPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, link)?;
    let preflight = preflight_patch_region_link_arrow_bytes(bytes, link, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode(
        Cursor::new(bytes),
        link,
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

/// Fully decode one managed patch-region Arrow artifact inside one integrity envelope.
pub fn validate_patch_region_link_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_patch_region_link_arrow_reader(reader, record, link, budgets)
    })
}

pub(crate) fn validate_patch_region_link_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionArrowPreflight, ColumnarError> {
    let encoded_len = reader
        .seek(std::io::SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_record(record, encoded_len, link)?;
    let preflight = preflight_reader(reader, record.content().digest(), link, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode(
        reader,
        link,
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

/// Verify borrowed patch-region Arrow bytes and mint a graph-bound runtime receipt.
pub fn verify_patch_region_link_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    graph: VerifiedPatchRegionInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchRegionLinkArtifact, ColumnarError> {
    crate::columnar::verify::<crate::columnar::ArrowIpc, crate::columnar::PatchRegionEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::PatchRegionVerifyContext { link, graph },
        budgets,
    )
}

/// Verify a managed patch-region Arrow artifact and mint a graph-bound runtime receipt.
pub fn verify_patch_region_link_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    link: &PatchRegionLink,
    graph: VerifiedPatchRegionInputArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchRegionLinkArtifact, VerifiedReaderError<ColumnarError>> {
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::columnar::ArrowIpc, crate::columnar::PatchRegionEntity>(
            &crate::columnar::PatchRegionVerifyContext { link, graph },
        )
    })
}

fn decode<R: Read + Seek>(
    source: R,
    link: &PatchRegionLink,
    retained_preflight: usize,
    maximum_batch_decoded: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    decode_stock_rows(
        source,
        link.nonzero_relations(),
        || schema(link),
        retained_preflight,
        maximum_batch_decoded,
        budgets,
    )
}

fn validate_record(
    record: &ArtifactRecord,
    encoded_len: u64,
    link: &PatchRegionLink,
) -> Result<(), ColumnarError> {
    validate_spatial_record(
        record,
        encoded_len,
        role(),
        SpatialPhysicalEncoding::Arrow,
        link.nonzero_relation_count(),
        &patch_region_dependencies(link),
    )
}
