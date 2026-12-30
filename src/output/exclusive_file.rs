use std::{fs::File, path::Path};

use crate::{
    exclusive_file_output::{self, ExclusiveFileError, NewOutputError},
    MarklabError, Result,
};

pub(crate) fn publish_exclusive_file(
    path: &Path,
    staging_namespace: &str,
    create_parent: bool,
    write: impl FnOnce(&mut File) -> Result<()>,
) -> Result<()> {
    exclusive_file_output::publish_exclusive_file(path, staging_namespace, create_parent, write)
        .map_err(|error| match error {
            ExclusiveFileError::OutputExists => {
                MarklabError::Validation(format!("output already exists: {}", path.display()))
            }
            ExclusiveFileError::OutputMustNameFile => MarklabError::Validation(format!(
                "output path must name a file: {}",
                path.display()
            )),
            ExclusiveFileError::Io { path, source } => MarklabError::io(path, source),
            ExclusiveFileError::Write(error) => error,
        })
}

pub(crate) fn require_new_outputs<'a>(outputs: impl IntoIterator<Item = &'a Path>) -> Result<()> {
    exclusive_file_output::require_new_outputs(outputs).map_err(|error| match error {
        NewOutputError::Rejected(message) => MarklabError::Validation(message),
        NewOutputError::Io { path, source } => MarklabError::io(path, source),
    })
}
