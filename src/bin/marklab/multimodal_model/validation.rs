use marklab_bayes::is_worker_timeout;
use std::path::PathBuf;

use marklab_topology::sha256_hex;

use super::super::topology::publish_json;
use super::worker_assets;
use crate::cli_error::CliError;
use crate::worker_process::{run_python_worker, WorkerBackend};
use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_bayes::backend_versions::SCIPY_VERSION;

pub(super) fn run_validation_suite(
    seed: u64,
    timeout_seconds: u64,
    out: PathBuf,
) -> Result<(), CliError> {
    if !is_worker_timeout(timeout_seconds) {
        return Err(CliError::Input(
            "multimodal validation timeout must be between 1 and 3600 seconds".into(),
        ));
    }
    let assets = worker_assets::load("marklab_multimodal_validation_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.multimodal_validation_request",
        "version": 1,
        "backend": {
            "name": "numpy_scipy_exact_synthetic_controls",
            "numpy_version": NUMPY_VERSION,
            "scipy_version": SCIPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "seed": seed
    });
    let request_bytes = serde_json::to_vec(&request)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &request_bytes,
        timeout_seconds,
        WorkerBackend::jax_cpu("NumPy/SciPy worker"),
    )?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["format"] != "marklab.multimodal_bayesian_validation_suite"
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&request_bytes)
        || !matches!(
            result["overall_status"].as_str(),
            Some("partial_external_evidence_required" | "failed_synthetic_control")
        )
        || result["claim_status"] != "synthetic_validation_ledger_with_explicit_gaps"
    {
        return Err(CliError::Backend(
            "multimodal validation result identity mismatch".into(),
        ));
    }
    publish_json(&out, &result)
}
