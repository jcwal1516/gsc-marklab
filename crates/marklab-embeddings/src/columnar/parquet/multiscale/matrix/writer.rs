use std::{io::Write, mem::size_of, sync::Arc};

use arrow::datatypes::Schema;

use crate::{PatchEmbeddingTable, RegionEmbeddingTable, SlideEmbeddingTable};

use super::profile::{schema, writer_properties};
use crate::columnar::{
    multiscale::{
        build_matrix_batch, matrix_decoded_bytes, validate_matrix_domain, MultiscaleMatrixTable,
    },
    parquet::{
        columns::write_row_groups,
        memory::{estimate_writer, GroupInput, WriterEstimates},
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
    let schema = schema(table)?;
    writer_estimates(&schema, table)?.enforce(budgets)?;

    let written = write_row_groups(
        output,
        Arc::new(schema),
        writer_properties(table)?,
        table.row_count(),
        budgets,
        |schema, start, end| {
            build_matrix_batch(schema, table, start, end, ColumnarError::ParquetWriter)
        },
    )?;
    Ok(ColumnarWriteSummary::new(
        written.content_digest(),
        written.encoded_byte_len(),
        written.row_count(),
        table.dimension(),
    ))
}

fn writer_estimates(
    schema: &Schema,
    table: &dyn MultiscaleMatrixTable,
) -> Result<WriterEstimates, ColumnarError> {
    let dimension = usize::try_from(table.dimension()).map_err(|_| ColumnarError::SizeOverflow)?;
    let row_count = table.row_count();
    estimate_writer(
        schema,
        row_count,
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
