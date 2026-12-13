use crate::columnar::arrow::multiscale::preflight::preflight_summary;
use std::io::{Cursor, Read, Seek, SeekFrom};

use arrow_ipc::convert::try_fb_to_schema;
use marklab_project::ContentDigest;

use crate::{CellPatchAssignment, CellPatchEdge, CellPatchLink};

#[cfg(test)]
use super::super::super::physical::validate_record_batch_features;
use super::super::super::physical::{
    decode_footer, read_footer, traverse_record_batches, validate_footer_features,
};
use super::profile::{
    arrow_failure, expected_schema, validate_flatbuffer_schema, CellPatchArrowProfile,
};
use crate::columnar::{
    arrow::{
        columns::{validate_record_message, BitmapPadding, BodyChecks},
        profile::{EOS_BYTES, RECORD_BATCH_ROWS},
    },
    logical::aggregate_decoded_bytes,
    multiscale::{enforce_decoded_budget, enforce_file_budget},
    ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
};

/// Assignment bodies check every bitmap before any values and report a negative text offset as
/// an invalid buffer.
const BODY_CHECKS: BodyChecks = BodyChecks {
    bitmaps_first: true,
    negative_offset: ArrowIpcFailure::InvalidBuffers,
    padding: BitmapPadding::Clear,
};

/// Edge bodies check each required bitmap before its values, then both weight bitmaps, which
/// fill whole bytes when no weight is null.
const EDGE_BODY_CHECKS: BodyChecks = BodyChecks {
    bitmaps_first: false,
    negative_offset: ArrowIpcFailure::InvalidBuffers,
    padding: BitmapPadding::SetWithoutNulls,
};

preflight_summary!(
    CellPatchAssignmentArrowPreflight,
    "Validated structural declaration for one canonical cell-patch Arrow table."
);
preflight_summary!(
    CellPatchEdgeArrowPreflight,
    "Validated structural declaration for one canonical cell-patch Arrow table."
);

#[derive(Clone, Copy)]
pub(crate) struct CommonArrowPreflight {
    pub(super) row_count: u64,
    pub(super) record_batch_count: u32,
    pub(super) encoded_byte_len: u64,
    pub(super) content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
    pub(super) maximum_batch_decoded_bytes: usize,
}

/// Validate borrowed cell-patch assignment Arrow bytes through raw bounded preflight only.
pub fn preflight_cell_patch_assignment_table_arrow_bytes(
    bytes: &[u8],
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchAssignmentArrowPreflight, ColumnarError> {
    preflight_bytes(bytes, CellPatchArrowProfile::Assignment, link, budgets)
        .map(CellPatchAssignmentArrowPreflight::from_common)
}

/// Validate borrowed cell-patch edge Arrow bytes through raw bounded preflight only.
pub fn preflight_cell_patch_edge_table_arrow_bytes(
    bytes: &[u8],
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellPatchEdgeArrowPreflight, ColumnarError> {
    preflight_bytes(bytes, CellPatchArrowProfile::Edge, link, budgets)
        .map(CellPatchEdgeArrowPreflight::from_common)
}

fn preflight_bytes(
    bytes: &[u8],
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonArrowPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    preflight_reader(
        &mut Cursor::new(bytes),
        ContentDigest::from_bytes(bytes),
        profile,
        link,
        budgets,
    )
}

pub(super) fn preflight_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    content_digest: ContentDigest,
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CommonArrowPreflight, ColumnarError> {
    let encoded_byte_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_byte_len, budgets)?;
    let file_len = usize::try_from(encoded_byte_len).map_err(|_| ColumnarError::SizeOverflow)?;
    let (footer_start, footer_len, footer_bytes) = read_footer(reader, file_len, budgets)?;
    let footer = decode_footer(&footer_bytes)?;
    validate_footer_features(footer)?;
    let footer_schema = footer
        .schema()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidSchema))?;
    validate_flatbuffer_schema(footer_schema, profile, link)?;
    let schema = expected_schema(profile, link)?;
    if try_fb_to_schema(footer_schema).map_err(|_| arrow_failure(ArrowIpcFailure::InvalidSchema))?
        != schema
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    let row_count = profile.row_count(link);
    let expected_decoded_bytes = decoded_bytes(profile, link)?;
    enforce_decoded_budget(expected_decoded_bytes, budgets)?;
    let schema_end = super::super::super::physical::validate_schema_message(
        reader,
        file_len,
        footer_start,
        &schema,
        |schema| validate_flatbuffer_schema(schema, profile, link),
        |_bytes| Ok(()),
    )?;
    let blocks = footer
        .recordBatches()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidFooter))?;
    if blocks.len() != row_count.div_ceil(RECORD_BATCH_ROWS) {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    let traversal = traverse_record_batches(
        reader,
        file_len,
        footer_start,
        footer_len,
        schema_end,
        blocks.iter(),
        row_count,
        budgets,
        |message, body, declared_body_len, start, rows| match profile {
            CellPatchArrowProfile::Assignment => validate_record_message(
                message,
                body,
                declared_body_len,
                link.assignments(),
                start,
                rows,
                BODY_CHECKS,
            ),
            CellPatchArrowProfile::Edge => validate_record_message(
                message,
                body,
                declared_body_len,
                link.edges(),
                start,
                rows,
                EDGE_BODY_CHECKS,
            ),
        },
    )?;
    if traversal.end_offset != footer_start.saturating_sub(EOS_BYTES)
        || traversal.row_count != row_count
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    if traversal.decoded_bytes != expected_decoded_bytes {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    Ok(CommonArrowPreflight {
        row_count: u64::try_from(row_count).map_err(|_| ColumnarError::SizeOverflow)?,
        record_batch_count: u32::try_from(blocks.len()).map_err(|_| ColumnarError::SizeOverflow)?,
        encoded_byte_len,
        content_digest,
        retained_preflight_bytes: traversal.retained_preflight_bytes,
        maximum_batch_decoded_bytes: usize::try_from(traversal.maximum_batch_decoded_bytes)
            .map_err(|_| ColumnarError::SizeOverflow)?,
    })
}

fn decoded_bytes(
    profile: CellPatchArrowProfile,
    link: &CellPatchLink,
) -> Result<u64, ColumnarError> {
    match profile {
        CellPatchArrowProfile::Assignment => {
            aggregate_decoded_bytes::<CellPatchAssignment>(link.assignments(), RECORD_BATCH_ROWS)
        }
        CellPatchArrowProfile::Edge => {
            aggregate_decoded_bytes::<CellPatchEdge>(link.edges(), RECORD_BATCH_ROWS)
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow_ipc::{
        root_as_message, BodyCompressionBuilder, CompressionType, MessageBuilder, MessageHeader,
        MetadataVersion, RecordBatchBuilder,
    };
    use flatbuffers::{FlatBufferBuilder, WIPOffset};

    use super::{validate_record_batch_features, ArrowIpcFailure, BitmapPadding, ColumnarError};
    use crate::columnar::arrow::columns::validate_optional_bitmap;

    #[test]
    fn weight_bitmap_may_be_empty_only_without_null_weights() {
        // Arrow 60 writes no bitmap for a column without nulls.
        validate_optional_bitmap(&[], 3, |_| true, BitmapPadding::SetWithoutNulls)
            .expect("all weights present");
        assert!(matches!(
            validate_optional_bitmap(&[], 3, |_| false, BitmapPadding::SetWithoutNulls),
            Err(ColumnarError::Arrow {
                reason: ArrowIpcFailure::InvalidBuffers,
            })
        ));
    }

    #[test]
    fn record_batch_feature_gate_rejects_compression_and_variadic_buffers() {
        for (with_compression, with_variadic) in [(true, false), (false, true)] {
            let mut builder = FlatBufferBuilder::new();
            let variadic = with_variadic.then(|| builder.create_vector(&[1_i64]));
            let compression = if with_compression {
                let mut compression = BodyCompressionBuilder::new(&mut builder);
                compression.add_codec(CompressionType::LZ4_FRAME);
                Some(compression.finish())
            } else {
                None
            };
            let batch = {
                let mut batch = RecordBatchBuilder::new(&mut builder);
                if let Some(compression) = compression {
                    batch.add_compression(compression);
                }
                if let Some(variadic) = variadic {
                    batch.add_variadicBufferCounts(variadic);
                }
                batch.finish()
            };
            let message = {
                let mut message = MessageBuilder::new(&mut builder);
                message.add_version(MetadataVersion::V5);
                message.add_header_type(MessageHeader::RecordBatch);
                message.add_header(WIPOffset::new(batch.value()));
                message.finish()
            };
            builder.finish(message, None);
            let batch = root_as_message(builder.finished_data())
                .expect("message")
                .header_as_record_batch()
                .expect("record batch");
            assert_eq!(
                validate_record_batch_features(batch),
                Err(ColumnarError::Arrow {
                    reason: ArrowIpcFailure::ForbiddenFeature,
                })
            );
        }
    }
}
