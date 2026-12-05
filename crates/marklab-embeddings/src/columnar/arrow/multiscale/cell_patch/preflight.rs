use crate::columnar::arrow::multiscale::preflight::preflight_summary;
use std::io::{Cursor, Read, Seek, SeekFrom};

use arrow_ipc::convert::try_fb_to_schema;
use marklab_project::ContentDigest;

use crate::{CellPatchAssignment, CellPatchAssignmentMode, CellPatchLink};

#[cfg(test)]
use super::super::super::physical::validate_record_batch_features;
use super::super::super::physical::{
    checked_range, decode_footer, nonnegative_i64, read_footer, traverse_record_batches,
    validate_footer_features, validity_bytes, BufferLength,
};
use super::profile::{
    arrow_failure, expected_schema, validate_flatbuffer_schema, CellPatchArrowProfile,
    EDGE_BUFFERS, EDGE_FIELDS,
};
use crate::columnar::{
    arrow::{
        columns::{
            charged_bytes, decode_record_rows, validate_all_valid, validate_ranges,
            validate_record_message, validate_u64, validate_utf8, BodyChecks,
        },
        profile::{EOS_BYTES, RECORD_BATCH_ROWS},
    },
    logical::{aggregate_decoded_bytes, sum_blocks},
    multiscale::{edge_decoded_bytes, enforce_decoded_budget, enforce_file_budget},
    ArrowIpcFailure, ColumnarError, EmbeddingColumnarBudgets,
};

/// Cell-patch bodies check every required bitmap before any values and report a negative text
/// offset as an invalid buffer.
const BODY_CHECKS: BodyChecks = BodyChecks {
    bitmaps_first: true,
    negative_offset: ArrowIpcFailure::InvalidBuffers,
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
            CellPatchArrowProfile::Edge => {
                validate_edge_message(message, body, declared_body_len, start, rows, link)
            }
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

/// Validate one edge record-batch message; the weight columns are all null or all present by
/// mode.
fn validate_edge_message(
    message_bytes: &[u8],
    body: &[u8],
    declared_body_len: i64,
    start: usize,
    rows: usize,
    link: &CellPatchLink,
) -> Result<u64, ColumnarError> {
    let batch = decode_record_rows(message_bytes, body, declared_body_len, rows)?;
    let nodes = batch
        .nodes()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidFieldNodes))?;
    validate_edge_nodes(nodes, rows, link.mode())?;
    let buffers = batch
        .buffers()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidBuffers))?;
    if buffers.len() != EDGE_BUFFERS {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    let lengths = edge_buffer_lengths(link, start, rows)?;
    let ranges = validate_ranges(buffers, body, &lengths)?;
    validate_edge_rows(body, &ranges, link, start, rows)?;
    charged_bytes(&lengths)
}

fn validate_edge_nodes(
    nodes: flatbuffers::Vector<'_, arrow_ipc::FieldNode>,
    rows: usize,
    mode: CellPatchAssignmentMode,
) -> Result<(), ColumnarError> {
    if nodes.len() != EDGE_FIELDS {
        return Err(arrow_failure(ArrowIpcFailure::InvalidFieldNodes));
    }
    for (index, node) in nodes.iter().enumerate() {
        let expected_nulls = match (index, mode) {
            (2 | 3, CellPatchAssignmentMode::ContainedShared) => rows,
            _ => 0,
        };
        if nonnegative_i64(node.length(), ArrowIpcFailure::InvalidFieldNodes)? != rows
            || nonnegative_i64(node.null_count(), ArrowIpcFailure::InvalidFieldNodes)?
                != expected_nulls
        {
            return Err(arrow_failure(ArrowIpcFailure::InvalidFieldNodes));
        }
    }
    Ok(())
}

fn edge_buffer_lengths(
    link: &CellPatchLink,
    start: usize,
    rows: usize,
) -> Result<Vec<BufferLength>, ColumnarError> {
    let validity = BufferLength::Validity(validity_bytes(rows)?);
    let offsets = rows
        .checked_add(1)
        .and_then(|value| value.checked_mul(size_of::<i32>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let values = rows
        .checked_mul(size_of::<u64>())
        .ok_or(ColumnarError::SizeOverflow)?;
    let (offsets, values) = (BufferLength::Exact(offsets), BufferLength::Exact(values));
    let selected = &link.edges()[checked_range(start, rows)?];
    let patches = selected.iter().try_fold(0_usize, |total, row| {
        total
            .checked_add(row.patch_id().as_str().len())
            .ok_or(ColumnarError::SizeOverflow)
    })?;
    Ok(vec![
        validity,
        values,
        validity,
        offsets,
        BufferLength::Exact(patches),
        validity,
        values,
        validity,
        values,
    ])
}

fn validate_edge_rows(
    body: &[u8],
    ranges: &[std::ops::Range<usize>],
    link: &CellPatchLink,
    start: usize,
    rows: usize,
) -> Result<(), ColumnarError> {
    let selected = &link.edges()[checked_range(start, rows)?];
    validate_all_valid(&body[ranges[0].clone()])?;
    validate_u64(
        &body[ranges[1].clone()],
        selected.iter().map(|row| row.assignment_row()),
    )?;
    validate_all_valid(&body[ranges[2].clone()])?;
    validate_utf8(
        &body[ranges[3].clone()],
        &body[ranges[4].clone()],
        selected.iter().map(|row| row.patch_id().as_str()),
        BODY_CHECKS.negative_offset,
    )?;
    validate_weight_bitmap(&body[ranges[5].clone()], rows, link.mode())?;
    validate_weight_bitmap(&body[ranges[7].clone()], rows, link.mode())?;
    validate_u64(
        &body[ranges[6].clone()],
        selected
            .iter()
            .map(|row| row.weight().map_or(0, |weight| weight.numerator())),
    )?;
    validate_u64(
        &body[ranges[8].clone()],
        selected
            .iter()
            .map(|row| row.weight().map_or(0, |weight| weight.denominator())),
    )
}

fn validate_weight_bitmap(
    bytes: &[u8],
    rows: usize,
    mode: CellPatchAssignmentMode,
) -> Result<(), ColumnarError> {
    // Arrow 60 writes an empty bitmap for a column without nulls.
    if bytes.is_empty() && mode == CellPatchAssignmentMode::DeclaredWeightedInterpolation {
        return Ok(());
    }
    let expected = vec![
        match mode {
            CellPatchAssignmentMode::ContainedShared => 0,
            CellPatchAssignmentMode::DeclaredWeightedInterpolation => u8::MAX,
        };
        validity_bytes(rows)?
    ];
    if bytes != expected {
        return Err(arrow_failure(ArrowIpcFailure::InvalidBuffers));
    }
    Ok(())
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
            sum_blocks(link.edges(), RECORD_BATCH_ROWS, edge_decoded_bytes)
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

    use super::{
        validate_record_batch_features, validate_weight_bitmap, ArrowIpcFailure, ColumnarError,
    };
    use crate::CellPatchAssignmentMode;

    #[test]
    fn weight_bitmap_may_be_empty_only_without_null_weights() {
        // Arrow 60 writes no bitmap for a column without nulls.
        validate_weight_bitmap(
            &[],
            3,
            CellPatchAssignmentMode::DeclaredWeightedInterpolation,
        )
        .expect("all weights present");
        assert!(matches!(
            validate_weight_bitmap(&[], 3, CellPatchAssignmentMode::ContainedShared),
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
