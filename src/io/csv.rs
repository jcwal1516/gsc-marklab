mod decoder;
mod schema;

pub(crate) use decoder::visit_decoded_file;

#[cfg(test)]
pub fn load_pattern_csv_with_diagnostics(
    path: impl AsRef<std::path::Path>,
    mask: &crate::TumorMask,
) -> crate::Result<super::PatternLoadResult> {
    super::PatternLoader::new(mask).load_with_diagnostics(path)
}
