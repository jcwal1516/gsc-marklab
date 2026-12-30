use marklab_embeddings::analysis::{
    EmbeddingKernelKind, MultiscaleEmbeddingSummary, MultiscaleKernelError, MultiscaleKernelWeight,
};

use crate::cli_error::CliError;

pub(crate) fn read_summaries(
    bytes: &[u8],
) -> Result<(Vec<MultiscaleEmbeddingSummary>, Vec<String>), CliError> {
    super::read_feature_rows(
        bytes,
        &["sample_id", "scale_um"],
        1,
        "multiscale summaries require sample_id,scale_um and embedding_* columns",
        "summary value",
        |row| {
            Ok(MultiscaleEmbeddingSummary {
                sample_id: row.text(0),
                scale_um: row
                    .number(1)
                    .map_err(|_| CliError::Input("summary scale is invalid".into()))?,
                embedding: row.features()?,
            })
        },
    )
}

pub(crate) fn read_weights(bytes: &[u8]) -> Result<Vec<MultiscaleKernelWeight>, CliError> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_reader(bytes);
    if reader.headers()?.iter().collect::<Vec<_>>() != ["scale_um", "weight"] {
        return Err(CliError::Input(
            "multiscale weight headers must be scale_um,weight".into(),
        ));
    }
    reader
        .records()
        .map(|record| {
            let record = record?;
            Ok(MultiscaleKernelWeight {
                scale_um: record[0]
                    .parse()
                    .map_err(|_| CliError::Input("weight scale is invalid".into()))?,
                weight: record[1]
                    .parse()
                    .map_err(|_| CliError::Input("scale weight is invalid".into()))?,
            })
        })
        .collect()
}

pub(crate) fn parse_base_kernel(value: &str) -> Result<EmbeddingKernelKind, CliError> {
    EmbeddingKernelKind::parse(value).map_err(|_| {
        CliError::Input("base kernel must be linear, cosine, rbf, or laplacian".into())
    })
}

pub(crate) fn map_error(error: MultiscaleKernelError) -> CliError {
    match error {
        MultiscaleKernelError::Invalid(message) => CliError::Input(message),
        MultiscaleKernelError::Numeric => CliError::Backend(error.to_string()),
    }
}
