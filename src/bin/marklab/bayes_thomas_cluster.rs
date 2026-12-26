use std::path::Path;

use marklab_bayes::advanced::thomas_cluster::{
    ThomasClusterInput, ThomasClusterRequest, ThomasClusterResult, ThomasClusterSbcInput,
    ThomasClusterSbcResult, THOMAS_WORKER,
};
use marklab_core::backend::{sha256_hex, WorkerError};

use super::topology::{publish_json, read_input};
use crate::cli_error::CliError;
use crate::worker_process::{installed_worker, run_python_worker, WorkerAssets, WorkerBackend};

const THOMAS_BACKEND: WorkerBackend = WorkerBackend::jax_cpu("NumPy/SciPy/ArviZ worker");

fn exchange<Response: serde::de::DeserializeOwned>(
    assets: &WorkerAssets,
    request: &impl serde::Serialize,
    timeout: u64,
    context: &str,
) -> Result<(Response, String), CliError> {
    let request_bytes = serde_json::to_vec(request)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &request_bytes,
        timeout,
        THOMAS_BACKEND,
    )?;
    Ok((decode(&response, context)?, sha256_hex(&request_bytes)))
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8], context: &str) -> Result<T, CliError> {
    serde_json::from_slice(bytes).map_err(|error| {
        CliError::Json(<serde_json::Error as serde::de::Error>::custom(format!(
            "{context} schema mismatch: {error}"
        )))
    })
}

fn worker_error(error: WorkerError) -> CliError {
    match error {
        WorkerError::InvalidSpec(message) => CliError::Input(message),
        other => CliError::Backend(other.to_string()),
    }
}

pub(crate) fn run_fit(input: &Path, out: &Path) -> Result<(), CliError> {
    let input: ThomasClusterInput = decode(&read_input(input)?, "Thomas cluster input")?;
    let timeout = input.timeout_seconds;
    let assets = installed_worker(THOMAS_WORKER)?;
    let request = ThomasClusterRequest::fit(
        input,
        assets.environment_lock_sha256.clone(),
        assets.worker_sha256.clone(),
    )
    .map_err(worker_error)?;
    let (result, request_sha256): (ThomasClusterResult, String) =
        exchange(&assets, &request, timeout, "Thomas cluster result")?;
    result
        .validate(&request, &request_sha256)
        .map_err(worker_error)?;
    publish_json(out, &result)
}

pub(crate) fn run_sbc(input: &Path, out: &Path) -> Result<(), CliError> {
    let input: ThomasClusterSbcInput = decode(&read_input(input)?, "Thomas cluster SBC input")?;
    let timeout = input.timeout_seconds;
    let assets = installed_worker(THOMAS_WORKER)?;
    let request = ThomasClusterRequest::sbc(
        input,
        assets.environment_lock_sha256.clone(),
        assets.worker_sha256.clone(),
    )
    .map_err(worker_error)?;
    let (result, request_sha256): (ThomasClusterSbcResult, String) =
        exchange(&assets, &request, timeout, "Thomas cluster SBC result")?;
    result
        .validate(&request, &request_sha256)
        .map_err(worker_error)?;
    publish_json(out, &result)
}
