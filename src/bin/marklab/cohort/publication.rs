use std::path::{Path, PathBuf};

use serde::Serialize;

use super::super::exclusive_json_output::{self, JsonPublicationError};
use super::CohortError;

impl JsonPublicationError for CohortError {
    fn invalid_output(message: String) -> Self {
        Self::Input(message)
    }

    fn output_io(path: PathBuf, source: std::io::Error) -> Self {
        Self::Output { path, source }
    }

    fn serialization(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

pub(super) fn publish_json(path: &Path, result: &impl Serialize) -> Result<(), CohortError> {
    exclusive_json_output::publish_json(path, result, "cohort")
}
