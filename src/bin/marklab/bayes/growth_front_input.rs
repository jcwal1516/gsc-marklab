use std::path::Path;

use marklab_simulation::GrowthFrontInitialPoint;
use serde::Deserialize;

use super::{read_input, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    initial: Vec<InitialPoint>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct InitialPoint {
    position_um: f64,
    density: f64,
}

impl From<InitialPoint> for GrowthFrontInitialPoint {
    fn from(point: InitialPoint) -> Self {
        Self {
            position_um: point.position_um,
            density: point.density,
        }
    }
}

pub(super) fn read_initial(
    path: &Path,
    invalid_message: &str,
) -> Result<(Vec<u8>, Vec<GrowthFrontInitialPoint>), CliError> {
    let bytes = read_input(path, invalid_message)?;
    let input: Input = serde_json::from_slice(&bytes)?;
    let initial = input.initial.into_iter().map(Into::into).collect();
    Ok((bytes, initial))
}
