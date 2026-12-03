use std::path::Path;

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

#[cfg(test)]
use crate::geom::mask::TumorMask;
use crate::{
    bounded_file,
    errors::{MarklabError, Result},
    io::{bounded_input_error, pattern_builder::PatternBuilder, PatternLoadResult},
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
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| MarklabError::Schema(error.to_string()))?;
    let reader = builder
        .build()
        .map_err(|error| MarklabError::Schema(error.to_string()))?;

    let decode_and_filter_span =
        tracing::info_span!("marklab_stage", stage_name = "decode_and_filter");
    let decode_and_filter_enter = decode_and_filter_span.enter();
    let mut source_row = 0;
    for batch in reader {
        let batch = batch.map_err(|error| MarklabError::Schema(error.to_string()))?;
        let columns = super::schema::BatchColumns::try_new(&batch)?;
        for row_index in 0..batch.num_rows() {
            source_row += 1;
            pattern_builder.push(super::row::decode_cell_row(&columns, row_index), source_row)?;
        }
    }
    drop(decode_and_filter_enter);
    pattern_builder.finish()
}
