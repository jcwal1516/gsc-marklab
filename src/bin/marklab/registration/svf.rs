use marklab_bayes::is_worker_timeout;
use std::path::PathBuf;

use serde::Deserialize;

use super::lddmm_landmarks::require_identifiers;
use crate::cli_error::CliError;
use crate::worker_process::{installed_worker, round_trip, WorkerBackend};

use super::{
    super::topology::{publish_json, read_input},
    RegistrationImage,
};
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_bayes::backend_versions::SCIPY_VERSION;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SvfSpec {
    fixed: RegistrationImage,
    moving: RegistrationImage,
    metric: String,
    regularization_weight: f64,
    squaring_steps: usize,
    maximum_iterations: usize,
    jacobian_tolerance: f64,
    timeout_seconds: u64,
}
pub(super) fn run_svf(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let spec: SvfSpec = serde_json::from_slice(&bytes)?;
    validate_svf(&spec)?;
    let assets = installed_worker("marklab_jax_svf_registration_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.jax_svf_registration_request",
        "version": 1,
        "backend": {
            "name": "jax_scipy_svf",
            "jax_version": JAX_VERSION,
            "scipy_version": SCIPY_VERSION,
            "numpy_version": NUMPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "Apache-2.0_plus_BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "fixed": spec.fixed,
        "moving": spec.moving,
        "metric": spec.metric,
        "regularization_weight": spec.regularization_weight,
        "squaring_steps": spec.squaring_steps,
        "maximum_iterations": spec.maximum_iterations,
        "jacobian_tolerance": spec.jacobian_tolerance
    });
    let result = round_trip(
        &assets,
        &request,
        spec.timeout_seconds,
        WorkerBackend::jax_cpu("JAX/SciPy worker"),
        "SVF registration result identity mismatch",
        |result| {
            result["format"] == "marklab.svf_diffeomorphic_registration"
                && result["claim_status"] == "experimental_synthetic_svf_diffeomorphism"
        },
    )?;
    publish_json(&out, &result)
}

fn validate_svf(spec: &SvfSpec) -> Result<(), CliError> {
    require_identifiers([
        ("SVF registration fixed frame", spec.fixed.frame.as_str()),
        ("SVF registration moving frame", spec.moving.frame.as_str()),
    ])?;
    let (height, width) = spec.fixed.size();
    if !(16..=64).contains(&height)
        || !(16..=64).contains(&width)
        || spec.moving.spacing_um != spec.fixed.spacing_um
        || !spec.fixed.is_finite_grid((height, width))
        || !spec.moving.is_finite_grid((height, width))
        || spec.fixed.frame == spec.moving.frame
        || spec.metric != "mean_squares_same_stain"
        || !spec.regularization_weight.is_finite()
        || spec.regularization_weight <= 0.0
        || !(1..=8).contains(&spec.squaring_steps)
        || !(10..=1_000).contains(&spec.maximum_iterations)
        || !spec.jacobian_tolerance.is_finite()
        || !(0.0..1.0).contains(&spec.jacobian_tolerance)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "SVF registration requires same-grid bounded finite images, same-stain mean squares, positive regularization, bounded scaling/squaring, and a positive Jacobian tolerance"
                .into(),
        ));
    }
    Ok(())
}
