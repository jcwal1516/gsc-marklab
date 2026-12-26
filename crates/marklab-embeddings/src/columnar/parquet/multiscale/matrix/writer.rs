use std::{io::Write, mem::size_of, sync::Arc};

use arrow::{
    array::{ArrayRef, FixedSizeListBuilder, Float32Builder, StringBuilder},
    datatypes::{DataType, Schema},
    record_batch::RecordBatch,
};

use crate::{PatchEmbeddingTable, RegionEmbeddingTable, SlideEmbeddingTable};

use super::profile::{schema, writer_properties, COLUMN_COUNT};
use crate::columnar::{
    multiscale::{matrix_decoded_bytes, validate_matrix_domain, MultiscaleMatrixTable},
    parquet::{
        columns::write_row_groups,
        memory::{enforce_footer_bound, estimate_writer, GroupInput, WriterEstimates},
        profile::ROW_GROUP_ROWS,
    },
    ColumnarError, ColumnarWriteSummary, EmbeddingColumnarBudgets,
};

macro_rules! typed_writer {
    ($name:ident, $table:ty) => {
        #[doc = "Write one exact deterministic multiscale Parquet matrix profile."]
        pub fn $name(
            output: &mut (dyn Write + Send),
            table: &$table,
            budgets: EmbeddingColumnarBudgets,
        ) -> Result<ColumnarWriteSummary, ColumnarError> {
            write_matrix_parquet(output, table, budgets)
        }
    };
}

typed_writer!(write_patch_embedding_table_parquet, PatchEmbeddingTable);
typed_writer!(write_region_embedding_table_parquet, RegionEmbeddingTable);
typed_writer!(write_slide_embedding_table_parquet, SlideEmbeddingTable);

fn write_matrix_parquet(
    output: &mut (dyn Write + Send),
    table: &dyn MultiscaleMatrixTable,
    budgets: EmbeddingColumnarBudgets,
) -> Result<ColumnarWriteSummary, ColumnarError> {
    validate_matrix_domain(table)?;
    enforce_footer_bound(table.row_count())?;
    writer_estimates(table)?.enforce(budgets)?;

    let written = write_row_groups(
        output,
        Arc::new(schema(table)?),
        writer_properties(table)?,
        table.row_count(),
        budgets,
        |schema, start, end| build_batch(schema, table, start, end),
    )?;
    Ok(ColumnarWriteSummary::new(
        written.content_digest(),
        written.encoded_byte_len(),
        written.row_count(),
        table.dimension(),
    ))
}

fn build_batch(
    schema: &Schema,
    table: &dyn MultiscaleMatrixTable,
    start: usize,
    end: usize,
) -> Result<RecordBatch, ColumnarError> {
    let rows = end.checked_sub(start).ok_or(ColumnarError::SizeOverflow)?;
    let dimension = usize::try_from(table.dimension()).map_err(|_| ColumnarError::SizeOverflow)?;
    let components = rows
        .checked_mul(dimension)
        .ok_or(ColumnarError::SizeOverflow)?;
    let (id_bytes, status_bytes) = text_bytes(table, start, end)?;
    let mut ids = StringBuilder::with_capacity(rows, id_bytes);
    let values = Float32Builder::with_capacity(components);
    let list_field = match schema.field(1).data_type() {
        DataType::FixedSizeList(field, length)
            if *length
                == i32::try_from(table.dimension()).map_err(|_| ColumnarError::SizeOverflow)? =>
        {
            Arc::clone(field)
        }
        _ => return Err(ColumnarError::ParquetWriter),
    };
    let mut embeddings = FixedSizeListBuilder::with_capacity(
        values,
        i32::try_from(table.dimension()).map_err(|_| ColumnarError::SizeOverflow)?,
        rows,
    )
    .with_field(list_field);
    let mut statuses = StringBuilder::with_capacity(rows, status_bytes);
    for index in start..end {
        let row = table
            .row(index)
            .map_err(|_| ColumnarError::ArtifactBindingMismatch)?;
        ids.append_value(row.id());
        if let Some(vector) = row.vector() {
            embeddings.values().append_slice(vector);
        } else {
            for _ in 0..dimension {
                embeddings.values().append_value(0.0);
            }
        }
        embeddings.append(true);
        statuses.append_value(row.status().wire_name());
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(ids.finish()),
        Arc::new(embeddings.finish()),
        Arc::new(statuses.finish()),
    ];
    RecordBatch::try_new(Arc::new(schema.clone()), columns)
        .map_err(|_| ColumnarError::ParquetWriter)
}

fn writer_estimates(table: &dyn MultiscaleMatrixTable) -> Result<WriterEstimates, ColumnarError> {
    let dimension = usize::try_from(table.dimension()).map_err(|_| ColumnarError::SizeOverflow)?;
    let row_count = table.row_count();
    estimate_writer(
        row_count,
        COLUMN_COUNT,
        (0..row_count).step_by(ROW_GROUP_ROWS).map(|start| {
            let end = row_count.min(start + ROW_GROUP_ROWS);
            let vector_bytes = (end - start)
                .checked_mul(dimension)
                .and_then(|components| components.checked_mul(size_of::<f32>()))
                .ok_or(ColumnarError::SizeOverflow)?;
            Ok(GroupInput {
                bytes: matrix_decoded_bytes(table, start, end)?,
                vector_bytes,
            })
        }),
    )
}

fn text_bytes(
    table: &dyn MultiscaleMatrixTable,
    start: usize,
    end: usize,
) -> Result<(usize, usize), ColumnarError> {
    (start..end).try_fold((0_usize, 0_usize), |(ids, statuses), index| {
        let row = table
            .row(index)
            .map_err(|_| ColumnarError::ArtifactBindingMismatch)?;
        Ok((
            ids.checked_add(row.id().len())
                .ok_or(ColumnarError::SizeOverflow)?,
            statuses
                .checked_add(row.status().wire_name().len())
                .ok_or(ColumnarError::SizeOverflow)?,
        ))
    })
}
