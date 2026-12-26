#[derive(Debug, thiserror::Error)]
pub enum ParquetError {
    /// The file or the requested output breaks the format, or a limit of this crate.
    #[error("Parquet error: {0}")]
    Invalid(String),
    #[error("Parquet error: {0} is not supported")]
    Unsupported(String),
    #[error("Parquet metadata error: {0}")]
    Metadata(#[from] thrift::Error),
    #[error("Parquet I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
}

pub(crate) type Result<T> = std::result::Result<T, ParquetError>;

pub(crate) fn invalid(message: impl Into<String>) -> ParquetError {
    ParquetError::Invalid(message.into())
}

pub(crate) fn unsupported(feature: impl Into<String>) -> ParquetError {
    ParquetError::Unsupported(feature.into())
}

pub(crate) fn truncated(what: &str) -> ParquetError {
    ParquetError::Invalid(format!("{what} ends early"))
}
