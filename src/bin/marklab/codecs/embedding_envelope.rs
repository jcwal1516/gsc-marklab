use marklab_embeddings::analysis::{EmbeddingEnvelopeError, EmbeddingEnvelopeRow};

use crate::cli_error::CliError;

pub(crate) fn read_rows(
    bytes: &[u8],
) -> Result<(Vec<EmbeddingEnvelopeRow>, Vec<String>), CliError> {
    super::read_feature_rows(
        bytes,
        &["object_id", "permutation_stratum", "x_um", "y_um"],
        2,
        "embedding envelope input requires object_id,permutation_stratum,x_um,y_um and at least two embedding_* columns",
        "embedding envelope numeric value in column",
        |row| {
            Ok(EmbeddingEnvelopeRow {
                object_id: row.text(0),
                permutation_stratum: row.text(1),
                x_um: row.number(2)?,
                y_um: row.number(3)?,
                embedding: row.features()?,
            })
        },
    )
}

pub(crate) fn map_error(error: EmbeddingEnvelopeError) -> CliError {
    match error {
        EmbeddingEnvelopeError::Invalid(message) => CliError::Input(message),
        EmbeddingEnvelopeError::Numeric(message) => CliError::Backend(message),
    }
}
