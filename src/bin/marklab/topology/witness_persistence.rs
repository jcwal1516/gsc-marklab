use std::path::{Path, PathBuf};

use marklab_topology::{
    WitnessPersistenceResult, WitnessPersistenceSpec, WitnessPersistenceWorkerRequest,
};

use super::{publish_json, read_input, CliError};
use crate::worker_process::{run_python_worker, worker_assets, WorkerBackend};

const WORKER: &str = "marklab_gudhi_witness_persistence_worker.py";
pub(super) const GUDHI_WORKER: WorkerBackend = WorkerBackend::jax_cpu("GUDHI worker");

pub(crate) struct PreparedWitnessPersistence {
    pub(crate) request: WitnessPersistenceWorkerRequest,
    pub(crate) request_bytes: Vec<u8>,
    pub(super) timeout_seconds: u64,
}

pub(crate) fn prepare_witness_persistence(
    input: &Path,
) -> Result<PreparedWitnessPersistence, CliError> {
    let bytes = read_input(input)?;
    let spec: WitnessPersistenceSpec = serde_json::from_slice(&bytes)?;
    let assets = worker_assets(&marklab::backend::python_backend_assets_root()?, WORKER)?;
    let timeout_seconds = spec.timeout_seconds;
    let request = WitnessPersistenceWorkerRequest::new(
        spec,
        assets.environment_lock_sha256,
        assets.worker_sha256,
    )
    .map_err(|error| CliError::Input(error.to_string()))?;
    let request_bytes = serde_json::to_vec(&request)?;
    Ok(PreparedWitnessPersistence {
        request,
        request_bytes,
        timeout_seconds,
    })
}

pub(crate) fn execute_witness_persistence(
    prepared: &PreparedWitnessPersistence,
) -> Result<WitnessPersistenceResult, CliError> {
    let assets = worker_assets(&marklab::backend::python_backend_assets_root()?, WORKER)?;
    if assets.environment_lock_sha256 != prepared.request.backend.environment_lock_sha256
        || assets.worker_sha256 != prepared.request.backend.worker_sha256
    {
        return Err(CliError::Backend(
            "GUDHI environment or worker changed after request preparation".into(),
        ));
    }
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &prepared.request_bytes,
        prepared.timeout_seconds,
        GUDHI_WORKER,
    )?;
    WitnessPersistenceResult::parse_and_validate(
        &response,
        &prepared.request,
        &prepared.request_bytes,
    )
    .map_err(|error| CliError::Backend(error.to_string()))
}

pub(super) fn run_witness_persistence(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let prepared = prepare_witness_persistence(&input)?;
    let result = execute_witness_persistence(&prepared)?;
    publish_json(&out, &result)
}
