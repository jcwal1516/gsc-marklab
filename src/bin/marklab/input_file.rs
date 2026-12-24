use std::path::Path;

use crate::{
    bounded_file::{self, BoundedFileError},
    cli_error::CliError,
};

pub(crate) fn read_regular_file(
    path: &Path,
    maximum_bytes: u64,
    invalid_message: &str,
) -> Result<Vec<u8>, CliError> {
    bounded_file::read(path, maximum_bytes)
        .map_err(|error| input_error(path, invalid_message, error))
}

pub(crate) fn read_specification(path: &Path) -> Result<Vec<u8>, CliError> {
    read_regular_file(
        path,
        16 * 1024 * 1024,
        "input must be a regular file within 16 MiB",
    )
}

fn input_error(path: &Path, invalid_message: &str, error: BoundedFileError) -> CliError {
    match error {
        BoundedFileError::NotRegular | BoundedFileError::TooLarge { .. } => {
            CliError::Input(invalid_message.into())
        }
        BoundedFileError::Io(source) => CliError::Io {
            path: path.to_owned(),
            source,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_file_validation_preserves_limit_and_error_precedence() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let file = directory.path().join("input.bin");
        std::fs::write(&file, b"abc").expect("fixture");

        assert_eq!(
            read_regular_file(&file, 3, "invalid fixture").expect("bounded file"),
            b"abc"
        );
        assert!(matches!(
            read_regular_file(&file, 2, "invalid fixture"),
            Err(CliError::Input(message)) if message == "invalid fixture"
        ));
        assert!(matches!(
            read_regular_file(directory.path(), 3, "invalid fixture"),
            Err(CliError::Input(message)) if message == "invalid fixture"
        ));
        assert!(matches!(
            read_regular_file(&directory.path().join("missing"), 3, "invalid fixture"),
            Err(CliError::Io { .. })
        ));
    }
}
