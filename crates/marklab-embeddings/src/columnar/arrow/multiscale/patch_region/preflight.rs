use std::io::{Cursor, Read, Seek, SeekFrom};

use arrow_ipc::convert::try_fb_to_schema;
use marklab_project::ContentDigest;

use crate::{PatchRegionDeclaration, PatchRegionLink};

use super::super::super::physical::{
    decode_footer, read_footer, traverse_record_batches, validate_footer_features,
};
use super::profile::{arrow_failure, schema, validate_flatbuffer_schema};
use crate::columnar::{
    arrow::{
        columns::{validate_record_message, BitmapPadding, BodyChecks},
        profile::{EOS_BYTES, RECORD_BATCH_ROWS},
    },
    logical::aggregate_decoded_bytes,
    multiscale::{enforce_decoded_budget, enforce_file_budget, validate_patch_region_domain},
    ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
};

/// Patch-region bodies check every bitmap before any values and report a negative text offset as
/// a non-canonical row.
const BODY_CHECKS: BodyChecks = BodyChecks {
    bitmaps_first: true,
    negative_offset: ArrowIpcFailure::InvalidCanonicalRows,
    padding: BitmapPadding::Clear,
};

/// Validated structural declaration for one canonical patch-region Arrow table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PatchRegionArrowPreflight {
    row_count: u64,
    record_batch_count: u32,
    encoded_byte_len: u64,
    content_digest: ContentDigest,
    pub(super) retained_preflight_bytes: usize,
    pub(super) maximum_batch_decoded_bytes: usize,
}

impl PatchRegionArrowPreflight {
    /// Exact canonical sparse nonzero row count.
    pub fn row_count(self) -> u64 {
        self.row_count
    }

    /// Number of canonical record batches.
    pub fn record_batch_count(self) -> u32 {
        self.record_batch_count
    }

    /// Exact encoded Arrow file length.
    pub fn encoded_byte_len(self) -> u64 {
        self.encoded_byte_len
    }

    /// SHA-256 of the exact preflighted bytes.
    pub fn content_digest(self) -> ContentDigest {
        self.content_digest
    }
}

/// Validate borrowed patch-region Arrow bytes through raw bounded preflight only.
pub fn preflight_patch_region_link_arrow_bytes(
    bytes: &[u8],
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionArrowPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    preflight_reader(
        &mut Cursor::new(bytes),
        ContentDigest::from_bytes(bytes),
        link,
        budgets,
    )
}

pub(super) fn preflight_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    content_digest: ContentDigest,
    link: &PatchRegionLink,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchRegionArrowPreflight, ColumnarError> {
    let encoded_byte_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_byte_len, budgets)?;
    validate_patch_region_domain(link)?;
    let canonical = link.nonzero_relations();
    let row_count = canonical.len();
    let expected_decoded = aggregate_decoded_bytes(canonical, RECORD_BATCH_ROWS)?;
    enforce_decoded_budget(expected_decoded, budgets)?;
    let file_len = usize::try_from(encoded_byte_len).map_err(|_| ColumnarError::SizeOverflow)?;
    let (footer_start, footer_len, footer_bytes) = read_footer(reader, file_len, budgets)?;
    let footer = decode_footer(&footer_bytes)?;
    validate_footer_features(footer)?;
    let footer_schema = footer
        .schema()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidSchema))?;
    validate_flatbuffer_schema(footer_schema, link)?;
    let expected_schema = schema(link)?;
    if try_fb_to_schema(footer_schema).map_err(|_| arrow_failure(ArrowIpcFailure::InvalidSchema))?
        != expected_schema
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    let schema_end = super::super::super::physical::validate_schema_message(
        reader,
        file_len,
        footer_start,
        &expected_schema,
        |schema| validate_flatbuffer_schema(schema, link),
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
        |message, body, declared_body_len, start, rows| {
            validate_record_message::<PatchRegionDeclaration>(
                message,
                body,
                declared_body_len,
                canonical,
                start,
                rows,
                BODY_CHECKS,
            )
        },
    )?;
    if traversal.end_offset != footer_start.saturating_sub(EOS_BYTES)
        || traversal.row_count != row_count
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    if traversal.decoded_bytes != expected_decoded {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    Ok(PatchRegionArrowPreflight {
        row_count: u64::try_from(row_count).map_err(|_| ColumnarError::SizeOverflow)?,
        record_batch_count: u32::try_from(blocks.len()).map_err(|_| ColumnarError::SizeOverflow)?,
        encoded_byte_len,
        content_digest,
        retained_preflight_bytes: traversal.retained_preflight_bytes,
        maximum_batch_decoded_bytes: usize::try_from(traversal.maximum_batch_decoded_bytes)
            .map_err(|_| ColumnarError::SizeOverflow)?,
    })
}

#[cfg(test)]
mod tests {
    use arrow_ipc::{
        root_as_message, BodyCompressionBuilder, CompressionType, MessageBuilder, MessageHeader,
        MetadataVersion, RecordBatchBuilder,
    };
    use flatbuffers::{FlatBufferBuilder, WIPOffset};

    use super::{ArrowIpcFailure, ColumnarError};
    use crate::columnar::arrow::physical::validate_record_batch_features;

    #[test]
    fn feature_guard_rejects_compression_and_variadic_buffers() {
        for (compression, variadic) in [(true, false), (false, true)] {
            let mut builder = FlatBufferBuilder::new();
            let variadic = variadic.then(|| builder.create_vector(&[1_i64]));
            let compression = compression.then(|| {
                let mut value = BodyCompressionBuilder::new(&mut builder);
                value.add_codec(CompressionType::LZ4_FRAME);
                value.finish()
            });
            let batch = {
                let mut value = RecordBatchBuilder::new(&mut builder);
                if let Some(compression) = compression {
                    value.add_compression(compression);
                }
                if let Some(variadic) = variadic {
                    value.add_variadicBufferCounts(variadic);
                }
                value.finish()
            };
            let message = {
                let mut value = MessageBuilder::new(&mut builder);
                value.add_version(MetadataVersion::V5);
                value.add_header_type(MessageHeader::RecordBatch);
                value.add_header(WIPOffset::new(batch.value()));
                value.finish()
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
