use std::io::{Cursor, Read, Seek, SeekFrom};

use arrow_ipc::convert::try_fb_to_schema;
use marklab_project::ContentDigest;

use crate::{ExpectedPatchSet, PatchEmbeddingContext, PatchFootprintSet, PatchOverlapGraph};

#[cfg(test)]
use super::super::physical::validate_record_batch_features;
use super::super::physical::{
    decode_footer, read_footer, traverse_record_batches, validate_footer_features,
};
use super::{
    super::{
        columns::{validate_record_message, BodyChecks},
        profile::{EOS_BYTES, RECORD_BATCH_ROWS},
    },
    profile::{arrow_failure, expected_schema, validate_flatbuffer_schema, SpatialArrowProfile},
};
use crate::columnar::{
    logical::aggregate_decoded_bytes,
    multiscale::{enforce_decoded_budget, enforce_file_budget},
    ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
};

/// Footprint and overlap bodies check each column's bitmap just before its values and report a
/// negative text offset as an invalid buffer.
const BODY_CHECKS: BodyChecks = BodyChecks {
    bitmaps_first: false,
    negative_offset: ArrowIpcFailure::InvalidBuffers,
};

macro_rules! preflight_summary {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub struct $name {
            row_count: u64,
            record_batch_count: u32,
            encoded_byte_len: u64,
            content_digest: ContentDigest,
            pub(super) retained_preflight_bytes: usize,
            pub(super) maximum_batch_decoded_bytes: usize,
        }

        impl $name {
            pub(super) fn from_common(common: CommonArrowPreflight) -> Self {
                Self {
                    row_count: common.row_count,
                    record_batch_count: common.record_batch_count,
                    encoded_byte_len: common.encoded_byte_len,
                    content_digest: common.content_digest,
                    retained_preflight_bytes: common.retained_preflight_bytes,
                    maximum_batch_decoded_bytes: common.maximum_batch_decoded_bytes,
                }
            }

            /// Exact canonical row count.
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
    };
}

pub(super) use preflight_summary;

preflight_summary!(
    PatchFootprintArrowPreflight,
    "Validated structural declaration for one canonical multiscale Arrow table."
);
preflight_summary!(
    PatchOverlapArrowPreflight,
    "Validated structural declaration for one canonical multiscale Arrow table."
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

/// Validate borrowed footprint Arrow bytes through raw bounded preflight only.
pub fn preflight_patch_footprint_set_arrow_bytes(
    bytes: &[u8],
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchFootprintArrowPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    preflight_reader(
        &mut Cursor::new(bytes),
        ContentDigest::from_bytes(bytes),
        SpatialArrowProfile::Footprint,
        expected,
        context,
        footprints,
        None,
        budgets,
    )
    .map(PatchFootprintArrowPreflight::from_common)
}

/// Validate borrowed overlap Arrow bytes through raw bounded preflight only.
pub fn preflight_patch_overlap_graph_arrow_bytes(
    bytes: &[u8],
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: &PatchOverlapGraph,
    budgets: EmbeddingColumnarBudgets,
) -> Result<PatchOverlapArrowPreflight, ColumnarError> {
    let encoded = u64::try_from(bytes.len()).map_err(|_| ColumnarError::SizeOverflow)?;
    enforce_file_budget(encoded, budgets)?;
    preflight_reader(
        &mut Cursor::new(bytes),
        ContentDigest::from_bytes(bytes),
        SpatialArrowProfile::Overlap,
        expected,
        context,
        footprints,
        Some(overlap),
        budgets,
    )
    .map(PatchOverlapArrowPreflight::from_common)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn preflight_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    content_digest: ContentDigest,
    profile: SpatialArrowProfile,
    expected: &ExpectedPatchSet,
    context: &PatchEmbeddingContext,
    footprints: &PatchFootprintSet,
    overlap: Option<&PatchOverlapGraph>,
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
    validate_flatbuffer_schema(
        footer_schema,
        profile,
        expected,
        context,
        footprints,
        overlap,
    )?;
    let schema = expected_schema(profile, expected, context, footprints, overlap)?;
    if try_fb_to_schema(footer_schema).map_err(|_| arrow_failure(ArrowIpcFailure::InvalidSchema))?
        != schema
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    let row_count = match profile {
        SpatialArrowProfile::Footprint => footprints.row_count(),
        SpatialArrowProfile::Overlap => overlap
            .ok_or(ColumnarError::ArtifactBindingMismatch)?
            .edge_count(),
    };
    let expected_decoded_bytes = match profile {
        SpatialArrowProfile::Footprint => {
            aggregate_decoded_bytes(footprints.footprints(), RECORD_BATCH_ROWS)?
        }
        SpatialArrowProfile::Overlap => aggregate_decoded_bytes(
            overlap
                .ok_or(ColumnarError::ArtifactBindingMismatch)?
                .edges(),
            RECORD_BATCH_ROWS,
        )?,
    };
    enforce_decoded_budget(expected_decoded_bytes, budgets)?;
    let schema_end = super::super::physical::validate_schema_message(
        reader,
        file_len,
        footer_start,
        &schema,
        |schema| {
            validate_flatbuffer_schema(schema, profile, expected, context, footprints, overlap)
        },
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
            SpatialArrowProfile::Footprint => validate_record_message(
                message,
                body,
                declared_body_len,
                footprints.footprints(),
                start,
                rows,
                BODY_CHECKS,
            ),
            SpatialArrowProfile::Overlap => validate_record_message(
                message,
                body,
                declared_body_len,
                overlap
                    .ok_or(ColumnarError::ArtifactBindingMismatch)?
                    .edges(),
                start,
                rows,
                BODY_CHECKS,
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

/// Require an all-valid bitmap: every byte set.
pub(super) fn validate_all_ones(bytes: &[u8]) -> Result<(), ColumnarError> {
    if bytes.iter().any(|byte| *byte != u8::MAX) {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow_ipc::{
        root_as_footer_with_opts, root_as_message_with_opts, Block, BodyCompression,
        BodyCompressionArgs, Footer, FooterArgs, KeyValue, KeyValueArgs, Message, MessageArgs,
        MessageHeader, MetadataVersion, RecordBatch, RecordBatchArgs,
    };
    use flatbuffers::FlatBufferBuilder;

    use super::*;
    use crate::columnar::arrow::physical::validate_footer_features;
    use crate::columnar::arrow::profile::{
        footer_verifier_options, message_verifier_options, ARROW_MAGIC, HEADER_BYTES,
        MAXIMUM_FOOTER_BYTES, TRAILER_BYTES,
    };

    fn footer_bytes(dictionary: bool, metadata_tables: usize) -> Vec<u8> {
        let mut builder = FlatBufferBuilder::new();
        let dictionaries = dictionary.then(|| builder.create_vector(&[Block::new(64, 64, 0)]));
        let empty_blocks: [Block; 0] = [];
        let record_batches = builder.create_vector(&empty_blocks);
        let mut entries = Vec::with_capacity(metadata_tables);
        for index in 0..metadata_tables {
            let key = builder.create_string(&format!("key-{index}"));
            let value = builder.create_string("value");
            entries.push(KeyValue::create(
                &mut builder,
                &KeyValueArgs {
                    key: Some(key),
                    value: Some(value),
                },
            ));
        }
        let custom_metadata = (!entries.is_empty()).then(|| builder.create_vector(&entries));
        let footer = Footer::create(
            &mut builder,
            &FooterArgs {
                version: MetadataVersion::V5,
                schema: None,
                dictionaries,
                recordBatches: Some(record_batches),
                custom_metadata,
            },
        );
        builder.finish(footer, None);
        builder.finished_data().to_vec()
    }

    fn record_message(compression: bool, variadic: bool, metadata_tables: usize) -> Vec<u8> {
        let mut builder = FlatBufferBuilder::new();
        let compression = compression
            .then(|| BodyCompression::create(&mut builder, &BodyCompressionArgs::default()));
        let variadic_buffer_counts = variadic.then(|| builder.create_vector(&[1_i64]));
        let batch = RecordBatch::create(
            &mut builder,
            &RecordBatchArgs {
                length: 1,
                nodes: None,
                buffers: None,
                compression,
                variadicBufferCounts: variadic_buffer_counts,
            },
        );
        let mut entries = Vec::with_capacity(metadata_tables);
        for index in 0..metadata_tables {
            let key = builder.create_string(&format!("key-{index}"));
            let value = builder.create_string("value");
            entries.push(KeyValue::create(
                &mut builder,
                &KeyValueArgs {
                    key: Some(key),
                    value: Some(value),
                },
            ));
        }
        let custom_metadata = (!entries.is_empty()).then(|| builder.create_vector(&entries));
        let message = Message::create(
            &mut builder,
            &MessageArgs {
                version: MetadataVersion::V5,
                header_type: MessageHeader::RecordBatch,
                header: Some(batch.as_union_value()),
                bodyLength: 0,
                custom_metadata,
            },
        );
        builder.finish(message, None);
        builder.finished_data().to_vec()
    }

    #[test]
    fn multiscale_arrow_feature_guards_reject_dictionaries_compression_and_variadic_buffers() {
        let dictionary = footer_bytes(true, 0);
        let footer = arrow_ipc::root_as_footer(&dictionary).expect("dictionary footer");
        assert!(matches!(
            validate_footer_features(footer),
            Err(ColumnarError::Arrow {
                reason: ArrowIpcFailure::ForbiddenFeature,
            })
        ));

        for bytes in [
            record_message(true, false, 0),
            record_message(false, true, 0),
        ] {
            let message = arrow_ipc::root_as_message(&bytes).expect("record message");
            let batch = message.header_as_record_batch().expect("record batch");
            assert!(matches!(
                validate_record_batch_features(batch),
                Err(ColumnarError::Arrow {
                    reason: ArrowIpcFailure::ForbiddenFeature,
                })
            ));
        }
    }

    #[test]
    fn multiscale_arrow_verifier_and_footer_limits_reject_hostile_declarations() {
        let table_heavy_footer = footer_bytes(false, 40);
        assert!(
            root_as_footer_with_opts(&footer_verifier_options(), &table_heavy_footer,).is_err()
        );

        let table_heavy_message = record_message(false, false, 40);
        assert!(
            root_as_message_with_opts(&message_verifier_options(), &table_heavy_message,).is_err()
        );

        let mut oversized = vec![0_u8; HEADER_BYTES + EOS_BYTES + TRAILER_BYTES];
        oversized[..ARROW_MAGIC.len()].copy_from_slice(ARROW_MAGIC);
        let trailer = oversized.len() - TRAILER_BYTES;
        oversized[trailer..trailer + 4]
            .copy_from_slice(&((MAXIMUM_FOOTER_BYTES + 1) as i32).to_le_bytes());
        oversized[trailer + 4..].copy_from_slice(ARROW_MAGIC);
        let length = oversized.len();
        assert!(matches!(
            read_footer(
                &mut Cursor::new(oversized),
                length,
                EmbeddingColumnarBudgets::new(u64::MAX, usize::MAX, usize::MAX, u64::MAX),
            ),
            Err(ColumnarError::Arrow {
                reason: ArrowIpcFailure::InvalidFooterLength,
            })
        ));
    }
}
