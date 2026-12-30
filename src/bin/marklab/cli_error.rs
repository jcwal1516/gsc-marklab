use std::path::PathBuf;

use marklab_bayes::{BayesError, BayesError::InvalidSpec};
use thiserror::Error;

use crate::{exclusive_file_output::NewOutputError, exclusive_json_output::JsonPublicationError};

#[derive(Debug, Error)]
pub(crate) enum CliError {
    #[error("invalid input: {0}")]
    Input(String),
    #[error("model failed: {0}")]
    Model(#[from] BayesError),
    #[error("backend failed: {0}")]
    Backend(String),
    #[error("cannot access {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid CSV input: {0}")]
    Csv(#[from] csv::Error),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<marklab::backend::PythonBackendRuntimeError> for CliError {
    fn from(error: marklab::backend::PythonBackendRuntimeError) -> Self {
        Self::Backend(error.to_string())
    }
}

impl From<NewOutputError> for CliError {
    fn from(error: NewOutputError) -> Self {
        match error {
            NewOutputError::Rejected(message) => Self::Input(message),
            NewOutputError::Io { path, source } => Self::Io { path, source },
        }
    }
}

impl JsonPublicationError for CliError {
    fn invalid_output(message: String) -> Self {
        Self::Input(message)
    }

    fn output_io(path: PathBuf, source: std::io::Error) -> Self {
        Self::Io { path, source }
    }

    fn serialization(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

pub(crate) fn require_identifier(subject: &str, value: &str) -> Result<(), CliError> {
    require_identifiers([(subject, value)])
}

pub(crate) fn require_identifiers<'a>(
    fields: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Result<(), CliError> {
    match fields
        .into_iter()
        .find(|(_, value)| !marklab_core::is_valid_identifier(value))
    {
        Some((subject, _)) => Err(CliError::Input(format!(
            "{subject} {}",
            marklab_core::IDENTIFIER_RULE
        ))),
        None => Ok(()),
    }
}

pub(crate) fn memory_budget(mib: usize) -> Result<usize, CliError> {
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Input("--memory-budget-mib is too large".into()))
}

pub(crate) fn schema_error(context: &str, error: serde_json::Error) -> CliError {
    CliError::Json(<serde_json::Error as serde::de::Error>::custom(format!(
        "{context} schema mismatch: {error}"
    )))
}

pub(crate) fn into_marklab_error(error: CliError) -> marklab::MarklabError {
    match error {
        CliError::Input(message) => marklab::MarklabError::Validation(message),
        CliError::Model(InvalidSpec(message)) => marklab::MarklabError::Validation(message),
        CliError::Model(error) => marklab::MarklabError::Compute(error.to_string()),
        CliError::Backend(message) => marklab::MarklabError::Compute(message),
        CliError::Io { path, source } => marklab::MarklabError::io(path, source),
        CliError::Csv(error) => marklab::MarklabError::Csv(error),
        CliError::Json(error) => marklab::MarklabError::Json(error),
    }
}
