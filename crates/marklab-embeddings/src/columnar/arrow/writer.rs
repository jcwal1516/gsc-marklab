use std::{
    io::{self, Write},
    ops::Range,
};

use arrow::{datatypes::Schema, record_batch::RecordBatch};
use marklab_project::{ContentDigest, ContentDigestWriter};

use crate::{CellEmbeddingTable, EmbeddingStatus};

use super::{
    super::{
        embedding_decoded_bytes, logical::build_embedding_batch,
        CellEmbeddingTablePhysicalBindings, ColumnarError, ColumnarWriteSummary,
        EmbeddingColumnarBudgets,
    },
    physical::{enforce_writer_budgets, write_record_batches},
    profile::{
        embedding_schema, validate_shape, validity_bytes, ALIGNMENT, MAXIMUM_MESSAGE_BYTES,
        RECORD_BATCH_ROWS,
    },
};

pub fn write_cell_embedding_table_arrow(
    output: &mut dyn Write,
    table: &CellEmbeddingTable,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ColumnarWriteSummary, ColumnarError> {
    validate_table_bindings(table, bindings)?;
    let row_count = table.row_count();
    let dimension = table.dimension();
    validate_shape(row_count, dimension)?;
    let (identifier_bytes, status_bytes) =
        text_bytes(table, 0..row_count, ColumnarError::ArrowWriter)?;
    let decoded_bytes = embedding_decoded_bytes(
        row_count,
        dimension,
        identifier_bytes,
        status_bytes,
        RECORD_BATCH_ROWS,
    )?;
    let maximum_batch_bytes = estimate_writer_batch_bytes(table, dimension)?;
    enforce_writer_budgets(row_count, decoded_bytes, maximum_batch_bytes, budgets)?;
    let schema = embedding_schema(dimension, bindings)?;
    let encoded =
        write_record_batches(output, &schema, row_count, budgets, |schema, start, end| {
            build_record_batch(table, schema, start, end, dimension)
        })?;
    Ok(ColumnarWriteSummary::new(
        encoded.content_digest,
        encoded.encoded_byte_len,
        encoded.row_count,
        dimension,
    ))
}

pub(crate) fn build_record_batch(
    table: &CellEmbeddingTable,
    schema: &Schema,
    start: usize,
    end: usize,
    dimension: u32,
) -> Result<RecordBatch, ColumnarError> {
    let rows = (start..end).map(|index| {
        table
            .row(index)
            .map(|row| (row.cell_id().as_str(), row.vector(), row.status()))
            .map_err(|_| ColumnarError::ArrowWriter)
    });
    let status_bytes = rows
        .len()
        .checked_mul(EmbeddingStatus::ExtractionFailed.wire_name().len())
        .ok_or(ColumnarError::SizeOverflow)?;
    build_embedding_batch(
        schema,
        dimension,
        rows,
        status_bytes,
        ColumnarError::ArrowWriter,
    )
}

/// Identifier and status bytes of `rows`.
pub(crate) fn text_bytes(
    table: &CellEmbeddingTable,
    rows: Range<usize>,
    failure: ColumnarError,
) -> Result<(usize, usize), ColumnarError> {
    let mut identifiers = 0_usize;
    let mut statuses = 0_usize;
    for index in rows {
        let row = table.row(index).map_err(|_| failure)?;
        identifiers = identifiers
            .checked_add(row.cell_id().as_str().len())
            .ok_or(ColumnarError::SizeOverflow)?;
        statuses = statuses
            .checked_add(row.status().wire_name().len())
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok((identifiers, statuses))
}

pub(crate) fn validate_table_bindings(
    table: &CellEmbeddingTable,
    bindings: CellEmbeddingTablePhysicalBindings,
) -> Result<(), ColumnarError> {
    if table.qc_summary().logical_digest() != bindings.table_logical_digest()
        || !table.matches_physical_bindings(
            bindings.expected_cells_artifact_id(),
            bindings.provenance_artifact_id(),
            bindings.row_link_logical_digest(),
        )
    {
        return Err(ColumnarError::ArtifactBindingMismatch);
    }
    Ok(())
}

fn estimate_writer_batch_bytes(
    table: &CellEmbeddingTable,
    dimension: u32,
) -> Result<usize, ColumnarError> {
    let row_count = table.row_count().min(RECORD_BATCH_ROWS);
    let identifier_bytes =
        (0..table.row_count())
            .step_by(RECORD_BATCH_ROWS)
            .try_fold(0_usize, |maximum, start| {
                let end = table.row_count().min(start + RECORD_BATCH_ROWS);
                text_bytes(table, start..end, ColumnarError::ArrowWriter)
                    .map(|(identifiers, _)| maximum.max(identifiers))
            })?;
    let component_bytes = row_count
        .checked_mul(usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?)
        .and_then(|value| value.checked_mul(size_of::<f32>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let offsets = row_count
        .checked_add(1)
        .and_then(|value| value.checked_mul(size_of::<i32>()))
        .ok_or(ColumnarError::SizeOverflow)?;
    let status_bytes = row_count
        .checked_mul(EmbeddingStatus::ExtractionFailed.wire_name().len())
        .ok_or(ColumnarError::SizeOverflow)?;
    let row_validity_bytes = validity_bytes(row_count)?;
    let value_validity_bytes = validity_bytes(
        row_count
            .checked_mul(usize::try_from(dimension).map_err(|_| ColumnarError::SizeOverflow)?)
            .ok_or(ColumnarError::SizeOverflow)?,
    )?;
    component_bytes
        .checked_add(identifier_bytes)
        .and_then(|value| value.checked_add(status_bytes))
        .and_then(|value| value.checked_add(offsets.checked_mul(2)?))
        .and_then(|value| value.checked_add(row_validity_bytes.checked_mul(3)?))
        .and_then(|value| value.checked_add(value_validity_bytes))
        .and_then(|value| value.checked_add(9 * (ALIGNMENT - 1)))
        .and_then(|value| value.checked_add(MAXIMUM_MESSAGE_BYTES))
        .ok_or(ColumnarError::SizeOverflow)
}

pub(super) struct DigestingWriter<'a> {
    output: &'a mut dyn Write,
    digest: ContentDigestWriter,
    byte_len: u64,
    maximum_file_bytes: u64,
    budget_exceeded: Option<u64>,
}

impl<'a> DigestingWriter<'a> {
    pub(super) fn new(output: &'a mut dyn Write, maximum_file_bytes: u64) -> Self {
        Self {
            output,
            digest: ContentDigestWriter::default(),
            byte_len: 0,
            maximum_file_bytes,
            budget_exceeded: None,
        }
    }

    pub(super) fn budget_exceeded(&self) -> Option<u64> {
        self.budget_exceeded
    }

    pub(super) fn finish(self) -> (ContentDigest, u64) {
        self.digest.finish()
    }
}

impl Write for DigestingWriter<'_> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let added =
            u64::try_from(buffer.len()).map_err(|_| io::Error::other("columnar size overflow"))?;
        let attempted = self
            .byte_len
            .checked_add(added)
            .ok_or_else(|| io::Error::other("columnar size overflow"))?;
        if attempted > self.maximum_file_bytes {
            self.budget_exceeded = Some(attempted);
            return Err(io::Error::other("columnar file budget exceeded"));
        }
        let written = self.output.write(buffer)?;
        self.digest.write_all(&buffer[..written])?;
        self.byte_len = self
            .byte_len
            .checked_add(
                u64::try_from(written).map_err(|_| io::Error::other("columnar size overflow"))?,
            )
            .ok_or_else(|| io::Error::other("columnar size overflow"))?;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}
