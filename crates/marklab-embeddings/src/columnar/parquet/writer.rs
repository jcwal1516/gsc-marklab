use std::{
    io::{self, Write},
    ops::Range,
    sync::Arc,
};

use marklab_project::{ContentDigest, ContentDigestWriter};

use crate::{CellEmbeddingTable, EmbeddingStatus};

use super::{
    super::{
        arrow::{build_embedding_record_batch, validate_embedding_table_bindings},
        enforce_decoded_budget, CellEmbeddingTablePhysicalBindings, ColumnarError,
        ColumnarWriteSummary, EmbeddingColumnarBudgets,
    },
    columns::write_row_groups,
    memory::{enforce_footer_bound, estimate_writer, GroupInput, WriterEstimates},
    profile::{
        embedding_decoded_bytes, embedding_schema, writer_properties, MAXIMUM_DIMENSION,
        MAXIMUM_ROWS, PARQUET_MAGIC, ROW_GROUP_ROWS, TRAILER_BYTES,
    },
};

/// Write the exact deterministic Parquet profile for a canonical embedding table.
///
/// The retained-byte budget excludes buffering owned by the caller-provided output sink.
pub fn write_cell_embedding_table_parquet(
    output: &mut (dyn Write + Send),
    table: &CellEmbeddingTable,
    bindings: CellEmbeddingTablePhysicalBindings,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ColumnarWriteSummary, ColumnarError> {
    validate_embedding_table_bindings(table, bindings)?;
    if table.dimension() > MAXIMUM_DIMENSION || table.row_count() > MAXIMUM_ROWS {
        return Err(ColumnarError::ParquetWriter);
    }
    let (identifier_bytes, status_bytes) = text_bytes(table, 0..table.row_count())?;
    let decoded_bytes = embedding_decoded_bytes(
        table.row_count(),
        table.dimension(),
        identifier_bytes,
        status_bytes,
    )?;
    enforce_decoded_budget(decoded_bytes, budgets)?;
    enforce_footer_bound(table.row_count())?;
    writer_estimates(table)?.enforce_working_memory(budgets)?;

    let written = write_row_groups(
        output,
        Arc::new(embedding_schema(table.dimension())?),
        writer_properties(bindings),
        table.row_count(),
        budgets,
        |schema, start, end| {
            build_embedding_record_batch(table, schema, start, end, table.dimension())
        },
    )?;
    Ok(ColumnarWriteSummary::new(
        written.content_digest(),
        written.encoded_byte_len(),
        written.row_count(),
        table.dimension(),
    ))
}

fn writer_estimates(table: &CellEmbeddingTable) -> Result<WriterEstimates, ColumnarError> {
    let dimension = usize::try_from(table.dimension()).map_err(|_| ColumnarError::SizeOverflow)?;
    let row_count = table.row_count();
    estimate_writer(
        row_count,
        3,
        (0..row_count).step_by(ROW_GROUP_ROWS).map(|start| {
            let rows = start..row_count.min(start + ROW_GROUP_ROWS);
            let (identifier_bytes, _) = text_bytes(table, rows.clone())?;
            // The batch builder makes room for the longest status in every row.
            let status_bytes = rows.len() * EmbeddingStatus::ExtractionFailed.wire_name().len();
            let vector_bytes = rows
                .len()
                .checked_mul(dimension)
                .and_then(|components| components.checked_mul(size_of::<f32>()))
                .ok_or(ColumnarError::SizeOverflow)?;
            let bytes = embedding_decoded_bytes(
                rows.len(),
                table.dimension(),
                identifier_bytes,
                status_bytes,
            )?;
            Ok(GroupInput {
                bytes: usize::try_from(bytes).map_err(|_| ColumnarError::SizeOverflow)?,
                vector_bytes,
            })
        }),
    )
}

fn text_bytes(
    table: &CellEmbeddingTable,
    rows: Range<usize>,
) -> Result<(usize, usize), ColumnarError> {
    let mut identifiers = 0_usize;
    let mut statuses = 0_usize;
    for index in rows {
        let row = table.row(index).map_err(|_| ColumnarError::ParquetWriter)?;
        identifiers = identifiers
            .checked_add(row.cell_id().as_str().len())
            .ok_or(ColumnarError::SizeOverflow)?;
        statuses = statuses
            .checked_add(row.status().wire_name().len())
            .ok_or(ColumnarError::SizeOverflow)?;
    }
    Ok((identifiers, statuses))
}

pub(super) struct ParquetDigestingWriter<'a> {
    output: &'a mut (dyn Write + Send),
    digest: ContentDigestWriter,
    byte_len: u64,
    maximum_file_bytes: u64,
    budget_exceeded: Option<u64>,
    trailer: [u8; TRAILER_BYTES],
}

impl<'a> ParquetDigestingWriter<'a> {
    pub(super) fn new(output: &'a mut (dyn Write + Send), maximum_file_bytes: u64) -> Self {
        Self {
            output,
            digest: ContentDigestWriter::default(),
            byte_len: 0,
            maximum_file_bytes,
            budget_exceeded: None,
            trailer: [0; TRAILER_BYTES],
        }
    }

    pub(super) fn budget_exceeded(&self) -> Option<u64> {
        self.budget_exceeded
    }

    pub(super) fn finish(self) -> (ContentDigest, u64) {
        self.digest.finish()
    }

    pub(super) fn require_footer_within(&self, maximum_bytes: usize) -> Result<(), ColumnarError> {
        let (length, magic) = self.trailer.split_at(TRAILER_BYTES - PARQUET_MAGIC.len());
        let complete = self.byte_len >= TRAILER_BYTES as u64 && magic == PARQUET_MAGIC;
        let footer_bytes = length
            .try_into()
            .map(u32::from_le_bytes)
            .map_err(|_| ColumnarError::ParquetWriter)?;
        match usize::try_from(footer_bytes) {
            Ok(bytes) if complete && bytes <= maximum_bytes => Ok(()),
            _ => Err(ColumnarError::ParquetWriter),
        }
    }
}

impl Write for ParquetDigestingWriter<'_> {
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
        let kept = written.min(TRAILER_BYTES);
        self.trailer.copy_within(kept.., 0);
        self.trailer[TRAILER_BYTES - kept..].copy_from_slice(&buffer[written - kept..written]);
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

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::ParquetDigestingWriter;

    #[test]
    fn footer_check_reads_the_trailer_across_split_writes() {
        let mut output = Vec::new();
        let mut sink = ParquetDigestingWriter::new(&mut output, 1024);
        sink.write_all(b"PAR1footer").expect("body");
        sink.write_all(&6_u32.to_le_bytes()[..3])
            .expect("split length");
        assert!(sink.require_footer_within(6).is_err(), "no trailer yet");
        sink.write_all(&6_u32.to_le_bytes()[3..])
            .expect("split length");
        sink.write_all(b"PA").expect("split magic");
        sink.write_all(b"R1").expect("split magic");
        assert!(sink.require_footer_within(6).is_ok());
        assert!(sink.require_footer_within(5).is_err());
    }
}
