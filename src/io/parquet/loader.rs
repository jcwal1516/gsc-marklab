use std::fs::File;

use marklab_parquet::{ParquetError, ParquetRecordBatchReaderBuilder};

use super::schema::{BatchColumns, COLUMN_NAMES};
use crate::{
    errors::{MarklabError, Result},
    io::row::DecodedCellRow,
};

pub(crate) fn visit_decoded_file(
    file: File,
    mut visit: impl FnMut(DecodedCellRow<'_>, usize) -> Result<()>,
) -> Result<()> {
    let schema_error = |error: ParquetError| MarklabError::Schema(error.to_string());
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(schema_error)?;
    let known = (0..)
        .zip(builder.schema().fields())
        .filter(|(_, field)| COLUMN_NAMES.contains(&field.name().as_str()))
        .map(|(index, _)| index)
        .collect();
    let reader = builder
        .with_projection(known)
        .build()
        .map_err(schema_error)?;
    let mut source_row = 0;
    for batch in reader {
        let batch = batch.map_err(schema_error)?;
        let columns = BatchColumns::try_new(&batch)?;
        for row_index in 0..batch.num_rows() {
            source_row += 1;
            visit(super::row::decode_cell_row(&columns, row_index), source_row)?;
        }
    }
    Ok(())
}
