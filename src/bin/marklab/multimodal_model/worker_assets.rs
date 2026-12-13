use crate::cli_error::CliError;
use crate::worker_process::{worker_assets, WorkerAssets};

/// Identify `worker_name` in the resolved runtime assets.
pub(super) fn load(worker_name: &str) -> Result<WorkerAssets, CliError> {
    worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        worker_name,
    )
}
