use std::path::Path;

#[cfg(test)]
use crate::geom::mask::TumorMask;
use crate::{
    errors::Result,
    io::{pattern_builder::PatternBuilder, PatternLoadResult},
};

mod decoder;
mod schema;

pub(crate) use decoder::visit_decoded_file;

#[cfg(test)]
pub fn load_pattern_csv_with_diagnostics(
    path: impl AsRef<Path>,
    mask: &TumorMask,
) -> Result<PatternLoadResult> {
    load_pattern_csv_with_builder(path.as_ref(), PatternBuilder::new(mask, "CSV"))
}

pub(crate) fn load_pattern_csv_with_builder(
    path: &Path,
    mut builder: PatternBuilder<'_>,
) -> Result<PatternLoadResult> {
    let decode_and_filter_span =
        tracing::info_span!("marklab_stage", stage_name = "decode_and_filter");
    let decode_and_filter_enter = decode_and_filter_span.enter();
    let maximum_bytes = builder.maximum_input_bytes();
    decoder::visit_decoded_rows(path, maximum_bytes, |row, row_number| {
        builder.push(row, row_number)
    })?;
    drop(decode_and_filter_enter);
    builder.finish()
}
