use marklab_bayes::is_worker_timeout;
use std::{collections::HashSet, path::PathBuf};

use marklab_topology::sha256_hex;
use serde::Deserialize;

use super::super::topology::{publish_json, read_input};
use crate::cli_error::CliError;
use crate::worker_process::{run_python_worker, worker_assets, WorkerBackend};
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_bayes::backend_versions::SCIPY_VERSION;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LddmmLandmarkSpec {
    source_frame: String,
    target_frame: String,
    source_landmarks: Vec<[f64; 2]>,
    target_landmarks: Vec<[f64; 2]>,
    kernel: String,
    kernel_scale_um: f64,
    data_weight: f64,
    time_steps: usize,
    maximum_iterations: usize,
    timeout_seconds: u64,
}
pub(super) fn run_lddmm_landmarks(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let spec: LddmmLandmarkSpec = serde_json::from_slice(&bytes)?;
    validate_lddmm_landmarks(&spec)?;
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        "marklab_jax_lddmm_landmark_worker.py",
    )?;
    let request = serde_json::json!({
        "format": "marklab.jax_lddmm_landmark_request",
        "version": 1,
        "backend": {
            "name": "jax_scipy_landmark_lddmm",
            "jax_version": JAX_VERSION,
            "scipy_version": SCIPY_VERSION,
            "numpy_version": NUMPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "Apache-2.0_plus_BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "source_frame": spec.source_frame,
        "target_frame": spec.target_frame,
        "source_landmarks": spec.source_landmarks,
        "target_landmarks": spec.target_landmarks,
        "kernel": spec.kernel,
        "kernel_scale_um": spec.kernel_scale_um,
        "data_weight": spec.data_weight,
        "time_steps": spec.time_steps,
        "maximum_iterations": spec.maximum_iterations
    });
    let request_bytes = serde_json::to_vec(&request)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &request_bytes,
        spec.timeout_seconds,
        WorkerBackend::jax_cpu("JAX/SciPy worker"),
    )?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["format"] != "marklab.lddmm_landmark_registration"
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&request_bytes)
        || result["claim_status"] != "experimental_synthetic_landmark_lddmm"
    {
        return Err(CliError::Backend(
            "LDDMM landmark result identity mismatch".into(),
        ));
    }
    publish_json(&out, &result)
}

/// How every identifier rejection in `registration` describes
/// `marklab_core::is_valid_identifier`'s rule.
const IDENTIFIER_RULE: &str = "must be a nonempty identifier of at most 255 bytes without \
     surrounding whitespace or control characters";

/// Reject the first `(subject, value)` whose value breaks the shared identifier rule.
pub(super) fn require_identifiers<'a>(
    fields: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Result<(), CliError> {
    match fields
        .into_iter()
        .find(|(_, value)| !marklab_core::is_valid_identifier(value))
    {
        Some((subject, _)) => Err(CliError::Input(format!("{subject} {IDENTIFIER_RULE}"))),
        None => Ok(()),
    }
}

/// Whether every landmark is finite and no two share a position; either signed zero is the
/// same coordinate.
pub(super) fn unique_points(points: &[[f64; 2]]) -> bool {
    let canonical = |value: f64| if value == 0.0 { 0.0_f64 } else { value };
    let mut unique = HashSet::new();
    points.iter().all(|point| {
        point.iter().all(|value| value.is_finite())
            && unique.insert(point.map(|value| canonical(value).to_bits()))
    })
}

fn validate_lddmm_landmarks(spec: &LddmmLandmarkSpec) -> Result<(), CliError> {
    require_identifiers([
        ("LDDMM source_frame", spec.source_frame.as_str()),
        ("LDDMM target_frame", spec.target_frame.as_str()),
    ])?;
    if spec.source_frame == spec.target_frame
        || !(3..=64).contains(&spec.source_landmarks.len())
        || spec.source_landmarks.len() != spec.target_landmarks.len()
        || !unique_points(&spec.source_landmarks)
        || !unique_points(&spec.target_landmarks)
        || spec.kernel != "gaussian"
        || !spec.kernel_scale_um.is_finite()
        || spec.kernel_scale_um <= 0.0
        || !spec.data_weight.is_finite()
        || spec.data_weight <= 0.0
        || !(8..=256).contains(&spec.time_steps)
        || !(10..=2_000).contains(&spec.maximum_iterations)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "landmark LDDMM requires unique paired physical landmarks/frames, a positive Gaussian kernel/data weight, and bounded shooting controls"
                .into(),
        ));
    }
    Ok(())
}
