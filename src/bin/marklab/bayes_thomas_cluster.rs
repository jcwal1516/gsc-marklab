//! `bayes advanced-cluster` and `bayes advanced-cluster-sbc`: the Bayesian Thomas cluster
//! process worker behind a validated, budgeted request.

use std::path::Path;

use marklab_bayes::advanced::thomas_cluster::{
    ThomasClusterInput, ThomasClusterRequest, ThomasClusterResult, ThomasClusterSbcInput,
    ThomasClusterSbcResult, THOMAS_WORKER,
};
use marklab_core::backend::{sha256_hex, WorkerError};

use super::topology::{publish_json, read_input};
use crate::cli_error::CliError;
use crate::worker_process::{run_python_worker, worker_assets, WorkerAssets, WorkerBackend};

const THOMAS_BACKEND: WorkerBackend = WorkerBackend::jax_cpu("NumPy/SciPy/ArviZ worker");

fn thomas_worker_assets() -> Result<WorkerAssets, CliError> {
    worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        THOMAS_WORKER,
    )
}

fn run_thomas_worker(
    assets: &WorkerAssets,
    request: &[u8],
    timeout: u64,
) -> Result<Vec<u8>, CliError> {
    run_python_worker(
        &assets.repository,
        &assets.worker_path,
        request,
        timeout,
        THOMAS_BACKEND,
    )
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
    let assets = thomas_worker_assets()?;
    let request = ThomasClusterRequest::fit(
        input,
        assets.environment_lock_sha256.clone(),
        assets.worker_sha256.clone(),
    )
    .map_err(worker_error)?;
    let request_bytes = serde_json::to_vec(&request)?;
    let response = run_thomas_worker(&assets, &request_bytes, timeout)?;
    let result: ThomasClusterResult = decode(&response, "Thomas cluster result")?;
    result
        .validate(&request, &sha256_hex(&request_bytes))
        .map_err(worker_error)?;
    publish_json(out, &result)
}

pub(crate) fn run_sbc(input: &Path, out: &Path) -> Result<(), CliError> {
    let input: ThomasClusterSbcInput = decode(&read_input(input)?, "Thomas cluster SBC input")?;
    let timeout = input.timeout_seconds;
    let assets = thomas_worker_assets()?;
    let request = ThomasClusterRequest::sbc(
        input,
        assets.environment_lock_sha256.clone(),
        assets.worker_sha256.clone(),
    )
    .map_err(worker_error)?;
    let request_bytes = serde_json::to_vec(&request)?;
    let response = run_thomas_worker(&assets, &request_bytes, timeout)?;
    let result: ThomasClusterSbcResult = decode(&response, "Thomas cluster SBC result")?;
    result
        .validate(&request, &sha256_hex(&request_bytes))
        .map_err(worker_error)?;
    publish_json(out, &result)
}
