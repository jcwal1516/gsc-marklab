use std::{
    io::{Read, Seek, SeekFrom},
    str::FromStr,
};

use arrow_ipc::convert::try_fb_to_schema;
use marklab_project::ContentDigest;

use crate::ExpectedCellSet;

use super::super::{
    enforce_file_budget, ArrowIpcFailure, CellEmbeddingTablePhysicalBindings, ColumnarError,
    EmbeddingColumnarBudgets,
};
use super::{
    physical::{
        checked_range, decode_footer, read_footer, traverse_record_batches, validate_schema_message,
    },
    preflight::{validate_record_batch_message, CellEmbeddingArrowPreflight},
    profile::{
        arrow_failure, component_bytes, embedding_schema, enforce_decoded_budget,
        validate_flatbuffer_schema, validate_shape, EOS_BYTES, METADATA_KEYS, RECORD_BATCH_ROWS,
    },
};

pub(super) fn preflight_cell_embedding_table_arrow_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    content_digest: ContentDigest,
    expected: &ExpectedCellSet,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
) -> Result<CellEmbeddingArrowPreflight, ColumnarError> {
    let encoded_byte_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    enforce_file_budget(encoded_byte_len, budgets)?;
    let file_len = usize::try_from(encoded_byte_len).map_err(|_| ColumnarError::SizeOverflow)?;
    let (footer_start, footer_length, footer_bytes) = read_footer(reader, file_len, budgets)?;
    let footer = decode_footer(&footer_bytes)?;
    if footer
        .custom_metadata()
        .is_some_and(|metadata| !metadata.is_empty())
    {
        return Err(arrow_failure(ArrowIpcFailure::FileCustomMetadata));
    }
    if footer
        .dictionaries()
        .is_some_and(|dictionaries| !dictionaries.is_empty())
    {
        return Err(arrow_failure(ArrowIpcFailure::DictionaryBatch));
    }

    let footer_schema = footer
        .schema()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidSchema))?;
    let dimension = validate_flatbuffer_schema(footer_schema, bindings)?;
    if try_fb_to_schema(footer_schema).map_err(|_| arrow_failure(ArrowIpcFailure::InvalidSchema))?
        != embedding_schema(dimension, bindings)?
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
    }
    validate_shape(expected.cells().len(), dimension)?;
    enforce_decoded_budget(component_bytes(expected.cells().len(), dimension)?, budgets)?;

    let expected_schema = embedding_schema(dimension, bindings)?;
    let schema_end = validate_schema_message(
        reader,
        file_len,
        footer_start,
        &expected_schema,
        |schema| {
            if validate_flatbuffer_schema(schema, bindings)? != dimension {
                return Err(arrow_failure(ArrowIpcFailure::InvalidSchema));
            }
            Ok(())
        },
        |_bytes| Ok(()),
    )?;
    let record_batches = footer
        .recordBatches()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidFooter))?;
    let record_batch_count = record_batches.len();
    if record_batch_count != expected.cells().len().div_ceil(RECORD_BATCH_ROWS) {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }

    let traversal = traverse_record_batches(
        reader,
        file_len,
        footer_start,
        footer_length,
        schema_end,
        record_batches.iter(),
        expected.cells().len(),
        budgets,
        |message, body, declared_body_length, start, rows| {
            let expected_cells = expected
                .cells()
                .get(checked_range(start, rows)?)
                .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidRowCount))?;
            validate_record_batch_message(
                message,
                body,
                declared_body_length,
                expected_cells,
                dimension,
            )
        },
    )?;
    if traversal.end_offset != footer_start - EOS_BYTES
        || traversal.row_count != expected.cells().len()
    {
        return Err(arrow_failure(ArrowIpcFailure::InvalidRowCount));
    }
    enforce_decoded_budget(traversal.decoded_bytes, budgets)?;
    Ok(CellEmbeddingArrowPreflight::new(
        u64::try_from(traversal.row_count).map_err(|_| ColumnarError::SizeOverflow)?,
        dimension,
        u32::try_from(record_batch_count).map_err(|_| ColumnarError::SizeOverflow)?,
        encoded_byte_len,
        content_digest,
        traversal.retained_preflight_bytes,
        usize::try_from(traversal.maximum_batch_decoded_bytes)
            .map_err(|_| ColumnarError::SizeOverflow)?,
    ))
}

pub(super) fn declared_table_logical_digest_reader<R: Read + Seek + ?Sized>(
    reader: &mut R,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ContentDigest, ColumnarError> {
    let encoded_byte_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|_| arrow_failure(ArrowIpcFailure::ArtifactRead))?;
    if encoded_byte_len > budgets.maximum_file_bytes() {
        return Err(ColumnarError::FileByteBudgetExceeded {
            observed: encoded_byte_len,
            maximum: budgets.maximum_file_bytes(),
        });
    }
    let file_len = usize::try_from(encoded_byte_len).map_err(|_| ColumnarError::SizeOverflow)?;
    let (_, _, footer_bytes) = read_footer(reader, file_len, budgets)?;
    let footer = decode_footer(&footer_bytes)?;
    let schema = footer
        .schema()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidSchema))?;
    let metadata = schema
        .custom_metadata()
        .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidApplicationMetadata))?;
    if metadata.len() != METADATA_KEYS.len() {
        return Err(arrow_failure(ArrowIpcFailure::InvalidApplicationMetadata));
    }
    let entry = metadata.get(2);
    if entry.key() != Some("marklab.logical_digest") {
        return Err(arrow_failure(ArrowIpcFailure::InvalidApplicationMetadata));
    }
    ContentDigest::from_str(
        entry
            .value()
            .ok_or_else(|| arrow_failure(ArrowIpcFailure::InvalidApplicationMetadata))?,
    )
    .map_err(|_| arrow_failure(ArrowIpcFailure::InvalidApplicationMetadata))
}
