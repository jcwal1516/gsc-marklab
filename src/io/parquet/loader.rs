use std::{fs::File, path::Path};

use marklab_parquet::{ParquetError, ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};

use super::schema::{BatchColumns, COLUMN_NAMES};
#[cfg(test)]
use crate::geom::mask::TumorMask;
use crate::{
    bounded_file,
    errors::{MarklabError, Result},
    io::{
        bounded_input_error, pattern_builder::PatternBuilder, row::DecodedCellRow,
        PatternLoadResult,
    },
};

#[cfg(test)]
pub fn load_pattern_parquet_with_diagnostics(
    path: impl AsRef<Path>,
    mask: &TumorMask,
) -> Result<PatternLoadResult> {
    load_pattern_parquet_with_builder(path.as_ref(), PatternBuilder::new(mask, "Parquet"))
}

pub(crate) fn load_pattern_parquet_with_builder(
    path: &Path,
    mut pattern_builder: PatternBuilder<'_>,
) -> Result<PatternLoadResult> {
    let file = bounded_file::open(path, pattern_builder.maximum_input_bytes())
        .map_err(|error| bounded_input_error(path, "cell table", error))?;
    let reader = batch_reader(file)?;

    let decode_and_filter_span =
        tracing::info_span!("marklab_stage", stage_name = "decode_and_filter");
    let decode_and_filter_enter = decode_and_filter_span.enter();
    visit_batches(reader, |row, source_row| {
        pattern_builder.push(row, source_row)
    })?;
    drop(decode_and_filter_enter);
    pattern_builder.finish()
}

pub(crate) fn visit_decoded_file(
    file: File,
    visit: impl FnMut(DecodedCellRow<'_>, usize) -> Result<()>,
) -> Result<()> {
    visit_batches(batch_reader(file)?, visit)
}

fn batch_reader(file: File) -> Result<ParquetRecordBatchReader<File>> {
    let schema_error = |error: ParquetError| MarklabError::Schema(error.to_string());
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(schema_error)?;
    let known = (0..)
        .zip(builder.schema().fields())
        .filter(|(_, field)| COLUMN_NAMES.contains(&field.name().as_str()))
        .map(|(index, _)| index)
        .collect();
    builder.with_projection(known).build().map_err(schema_error)
}

fn visit_batches(
    reader: ParquetRecordBatchReader<File>,
    mut visit: impl FnMut(DecodedCellRow<'_>, usize) -> Result<()>,
) -> Result<()> {
    let mut source_row = 0;
    for batch in reader {
        let batch = batch.map_err(|error| MarklabError::Schema(error.to_string()))?;
        let columns = BatchColumns::try_new(&batch)?;
        for row_index in 0..batch.num_rows() {
            source_row += 1;
            visit(super::row::decode_cell_row(&columns, row_index), source_row)?;
        }
    }
    Ok(())
}
