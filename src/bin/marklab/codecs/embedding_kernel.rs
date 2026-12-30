use marklab_embeddings::analysis::{EmbeddingKernelError, KernelEmbeddingRow};

use crate::cli_error::CliError;

pub(crate) fn read_rows(bytes: &[u8]) -> Result<(Vec<KernelEmbeddingRow>, Vec<String>), CliError> {
    super::read_feature_rows(
        bytes,
        &["object_id", "biological_unit", "split", "x_um", "y_um"],
        2,
        "kernel input requires object_id,biological_unit,split,x_um,y_um and at least two embedding_* columns",
        "kernel numeric value in column",
        |row| {
            Ok(KernelEmbeddingRow {
                object_id: row.text(0),
                biological_unit: row.text(1),
                split: row.text(2),
                x_um: row.number(3)?,
                y_um: row.number(4)?,
                embedding: row.features()?,
            })
        },
    )
}

pub(crate) fn map_error(error: EmbeddingKernelError) -> CliError {
    match error {
        EmbeddingKernelError::Invalid(message) => CliError::Input(message),
        EmbeddingKernelError::Numeric(message) => CliError::Backend(message),
    }
}
