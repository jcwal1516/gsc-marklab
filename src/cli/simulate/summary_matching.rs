use std::path::PathBuf;

use marklab_simulation::{summary_matching_loss, SimulationError, SummaryMatchingSpec};

use crate::{cli::project_output::write_new_file, MarklabError, Result};

pub(crate) fn run(input_path: PathBuf, output_path: PathBuf) -> Result<()> {
    let bytes = super::read_input(&input_path, "summary-matching")?;
    let spec: SummaryMatchingSpec = serde_json::from_slice(&bytes)?;
    let result = summary_matching_loss(spec).map_err(map)?;
    write_new_file(&output_path, &serde_json::to_vec_pretty(&result)?)
}

fn map(error: SimulationError) -> MarklabError {
    MarklabError::Validation(error.to_string())
}
