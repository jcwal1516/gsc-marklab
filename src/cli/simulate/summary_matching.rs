use std::path::PathBuf;

use marklab_simulation::{summary_matching_loss, SummaryMatchingSpec};

use crate::Result;

pub(crate) fn run(input_path: PathBuf, output_path: PathBuf) -> Result<()> {
    let bytes = super::read_input(&input_path, "summary-matching")?;
    let spec: SummaryMatchingSpec = serde_json::from_slice(&bytes)?;
    super::write_result(summary_matching_loss(spec), &output_path)
}
