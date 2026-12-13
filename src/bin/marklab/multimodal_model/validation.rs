use marklab_bayes::is_worker_timeout;
use std::path::PathBuf;

use super::super::topology::publish_json;
use super::worker_assets;
use crate::cli_error::CliError;
use crate::worker_process::{round_trip, WorkerBackend};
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
    let result = round_trip(
        &assets,
        &request,
        timeout_seconds,
        WorkerBackend::jax_cpu("NumPy/SciPy worker"),
        "multimodal validation result identity mismatch",
        |result| {
            result["format"] == "marklab.multimodal_bayesian_validation_suite"
                && matches!(
                    result["overall_status"].as_str(),
                    Some("partial_external_evidence_required" | "failed_synthetic_control")
                )
                && result["claim_status"] == "synthetic_validation_ledger_with_explicit_gaps"
        },
    )?;
    publish_json(&out, &result)
}
