use std::path::Path;

use serde::Serialize;

use super::{super::exclusive_json_output, CliError};
pub(crate) use crate::input_file::read_specification as read_input;

const MAXIMUM_INPUT_BYTES: u64 = 16 * 1024 * 1024;

pub(crate) fn read_required(path: &Path) -> Result<Vec<u8>, CliError> {
    let message = format!(
        "required backend artifact is missing, empty or too large: {}",
        path.display()
    );
    let bytes = crate::input_file::read_regular_file(path, MAXIMUM_INPUT_BYTES, &message).map_err(
        |error| match error {
            CliError::Input(message) => CliError::Backend(message),
            other => other,
        },
    )?;
    if bytes.is_empty() {
        return Err(CliError::Backend(message));
    }
    Ok(bytes)
}

pub(crate) fn publish_json(path: &Path, result: &impl Serialize) -> Result<(), CliError> {
    exclusive_json_output::publish_json(path, result, "topology")
}
