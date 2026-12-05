use std::io::{Cursor, Read, Seek};

use marklab_project::{ArtifactRecord, LocalArtifactStore, VerifiedReaderError};

use crate::{
    ExpectedPatchSet, PatchEmbeddingContext, PatchFootprintSet, PatchOverlapGraph,
    VerifiedDirectPatchEmbeddingArtifactGraph, VerifiedPatchFootprintArtifact,
    VerifiedPatchOverlapArtifact,
};

use super::{
    preflight::{
        preflight_patch_footprint_set_arrow_bytes, preflight_patch_overlap_graph_arrow_bytes,
        preflight_reader, PatchFootprintArrowPreflight, PatchOverlapArrowPreflight,
    },
    profile::{arrow_failure, expected_schema, SpatialArrowProfile},
};
use crate::{
    columnar::{
        admission::validate_identity,
        arrow::columns::decode_stock_rows,
        multiscale::{
            enforce_file_budget, footprint_dependencies, overlap_dependencies,
            validate_spatial_record,
        },
        ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
    },
    multiscale::physical::{SpatialArtifactRole, SpatialPhysicalEncoding},
};

/// Fully decode and validate borrowed canonical footprint Arrow bytes.
pub fn validate_patch_footprint_set_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchFootprintArrowPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_spatial_record(
        record,
        encoded_len,
        SpatialArtifactRole::Footprint,
        SpatialPhysicalEncoding::Arrow,
        footprints.row_count(),
        &footprint_dependencies(footprints),
    )?;
    let preflight =
        preflight_patch_footprint_set_arrow_bytes(bytes, expected, context, footprints, budgets)?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_arrow(
        Cursor::new(bytes),
        SpatialArrowProfile::Footprint,
        expected,
        context,
        footprints,
        None,
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

/// Fully decode and validate borrowed canonical overlap Arrow bytes.
pub fn validate_patch_overlap_graph_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchOverlapArrowPreflight, ColumnarError> {
    let encoded_len = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_spatial_record(
        record,
        encoded_len,
        SpatialArtifactRole::Overlap,
        SpatialPhysicalEncoding::Arrow,
        overlap.edge_count(),
        &overlap_dependencies(footprints, overlap),
    )?;
    let preflight = preflight_patch_overlap_graph_arrow_bytes(
        bytes, expected, context, footprints, overlap, budgets,
    )?;
    validate_identity(
        preflight.content_digest(),
        preflight.encoded_byte_len(),
        record,
    )?;
    decode_arrow(
        Cursor::new(bytes),
        SpatialArrowProfile::Overlap,
        expected,
        context,
        footprints,
        Some(overlap),
        preflight.retained_preflight_bytes,
        preflight.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(preflight)
}

/// Fully decode a managed footprint Arrow artifact inside one integrity envelope.
pub fn validate_patch_footprint_set_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchFootprintArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_patch_footprint_set_arrow_reader(
            reader, record, expected, context, footprints, budgets,
        )
    })
}

pub(crate) fn validate_patch_footprint_set_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchFootprintArrowPreflight, ColumnarError> {
    let encoded_len = reader
        .seek(std::io::SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_spatial_record(
        record,
        encoded_len,
        SpatialArtifactRole::Footprint,
        SpatialPhysicalEncoding::Arrow,
        footprints.row_count(),
        &footprint_dependencies(footprints),
    )?;
    let common = preflight_reader(
        reader,
        record.content().digest(),
        SpatialArrowProfile::Footprint,
        expected,
        context,
        footprints,
        None,
        budgets,
    )?;
    validate_identity(common.content_digest, common.encoded_byte_len, record)?;
    decode_arrow(
        reader,
        SpatialArrowProfile::Footprint,
        expected,
        context,
        footprints,
        None,
        common.retained_preflight_bytes,
        common.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(PatchFootprintArrowPreflight::from_common(common))
}

/// Fully decode a managed overlap Arrow artifact inside one integrity envelope.
pub fn validate_patch_overlap_graph_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchOverlapArrowPreflight, VerifiedReaderError<ColumnarError>> {
    store.with_verified_reader(record, |reader| {
        validate_patch_overlap_graph_arrow_reader(
            reader, record, expected, context, footprints, overlap, budgets,
        )
    })
}

pub(crate) fn validate_patch_overlap_graph_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchOverlapArrowPreflight, ColumnarError> {
    let encoded_len = reader
        .seek(std::io::SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_len, budgets)?;
    validate_spatial_record(
        record,
        encoded_len,
        SpatialArtifactRole::Overlap,
        SpatialPhysicalEncoding::Arrow,
        overlap.edge_count(),
        &overlap_dependencies(footprints, overlap),
    )?;
    let common = preflight_reader(
        reader,
        record.content().digest(),
        SpatialArrowProfile::Overlap,
        expected,
        context,
        footprints,
        Some(overlap),
        budgets,
    )?;
    validate_identity(common.content_digest, common.encoded_byte_len, record)?;
    decode_arrow(
        reader,
        SpatialArrowProfile::Overlap,
        expected,
        context,
        footprints,
        Some(overlap),
        common.retained_preflight_bytes,
        common.maximum_batch_decoded_bytes,
        budgets,
    )?;
    Ok(PatchOverlapArrowPreflight::from_common(common))
}

/// Verify borrowed footprint Arrow bytes and mint a graph-bound runtime receipt.
pub fn verify_patch_footprint_set_arrow_bytes(
    bytes: &[u8],
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchFootprintArtifact, ColumnarError> {
    crate::columnar::verify::<crate::columnar::ArrowIpc, crate::columnar::PatchFootprintEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::PatchFootprintVerifyContext {
            values: crate::columnar::PatchFootprintWriteContext {
                expected,
                context,
                footprints,
            },
            graph,
        },
        budgets,
    )
}

/// Verify a managed footprint Arrow artifact and mint a graph-bound runtime receipt.
pub fn verify_patch_footprint_set_arrow_from_store(
    store: &LocalArtifactStore,
    record: &ArtifactRecord,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    graph: VerifiedDirectPatchEmbeddingArtifactGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<VerifiedPatchFootprintArtifact, VerifiedReaderError<ColumnarError>> {
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::columnar::ArrowIpc, crate::columnar::PatchFootprintEntity>(
            &crate::columnar::PatchFootprintVerifyContext {
                values: crate::columnar::PatchFootprintWriteContext {
                    expected,
                    context,
                    footprints,
                },
                graph,
            },
        )
    })
}

/// Verify borrowed overlap Arrow bytes and mint a footprint- and graph-bound receipt.
#[allow(clippy::too_many_arguments)]
pub fn verify_patch_overlap_graph_arrow_bytes(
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
    crate::columnar::verify::<crate::columnar::ArrowIpc, crate::columnar::PatchOverlapEntity>(
        Cursor::new(bytes),
        record,
        &crate::columnar::PatchOverlapVerifyContext {
            values: crate::columnar::PatchOverlapWriteContext {
                expected,
                context,
                footprints,
                overlap,
            },
            verified_footprints,
            graph,
        },
        budgets,
    )
}

/// Verify a managed overlap Arrow artifact and mint a footprint- and graph-bound receipt.
#[allow(clippy::too_many_arguments)]
pub fn verify_patch_overlap_graph_arrow_from_store(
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
    crate::columnar::with_verified_columnar_reader(store, record, budgets, |reader| {
        reader.verify::<crate::columnar::ArrowIpc, crate::columnar::PatchOverlapEntity>(
            &crate::columnar::PatchOverlapVerifyContext {
                values: crate::columnar::PatchOverlapWriteContext {
                    expected,
                    context,
                    footprints,
                    overlap,
                },
                verified_footprints,
                graph,
            },
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_arrow<R: Read + Seek>(
    source: R,
    profile: SpatialArrowProfile,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
    retained_preflight_bytes: usize,
    maximum_batch_decoded_bytes: usize,
    budgets: EmbeddingColumnarBudgets,
) -> Result<(), ColumnarError> {
    let schema = || expected_schema(profile, expected, context, footprints, overlap);
    match profile {
        SpatialArrowProfile::Footprint => decode_stock_rows(
            source,
            footprints.footprints(),
            schema,
            retained_preflight_bytes,
            maximum_batch_decoded_bytes,
            budgets,
        ),
        SpatialArrowProfile::Overlap => decode_stock_rows(
            source,
            overlap
                .ok_or(ColumnarError::ArtifactBindingMismatch)?
                .edges(),
            schema,
            retained_preflight_bytes,
            maximum_batch_decoded_bytes,
            budgets,
        ),
    }
}
