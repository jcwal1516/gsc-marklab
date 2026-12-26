use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SpectrumError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("Bruker flex acquisition: {0}")]
    Bruker(String),
    #[error("text spectrum: {0}")]
    Text(String),
    #[error("invalid spectrum: {0}")]
    Spectrum(String),
    #[error("preprocessing step {index} ({step}): {message}")]
    Step {
        /// Zero-based position of the step in the declared list.
        index: usize,
        step: &'static str,
        message: String,
    },
    #[error("binning: {0}")]
    Binning(String),
}
