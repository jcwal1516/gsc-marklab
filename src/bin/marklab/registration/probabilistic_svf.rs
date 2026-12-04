use marklab_bayes::is_worker_timeout;
use std::path::PathBuf;

use marklab_topology::sha256_hex;
use serde::Deserialize;

use super::lddmm_landmarks::require_identifiers;
use crate::cli_error::CliError;
use crate::worker_process::{run_python_worker, worker_assets, WorkerBackend};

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
struct ProbabilisticSvfSpec {
    fixed: RegistrationImage,
    moving: RegistrationImage,
    velocity_family: String,
    prior_standard_deviation_pixels: f64,
    likelihood_noise_standard_deviation: f64,
    variational_samples: usize,
    posterior_draws: usize,
    maximum_iterations: usize,
    seed: u64,
    timeout_seconds: u64,
}
pub(super) fn run_probabilistic_svf(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let spec: ProbabilisticSvfSpec = serde_json::from_slice(&bytes)?;
    validate_probabilistic_svf(&spec)?;
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        "marklab_jax_probabilistic_svf_worker.py",
    )?;
    let request = serde_json::json!({
        "format": "marklab.jax_probabilistic_svf_request",
        "version": 1,
        "backend": {
            "name": "jax_scipy_variational_svf",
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
        "velocity_family": spec.velocity_family,
        "prior_standard_deviation_pixels": spec.prior_standard_deviation_pixels,
        "likelihood_noise_standard_deviation": spec.likelihood_noise_standard_deviation,
        "variational_samples": spec.variational_samples,
        "posterior_draws": spec.posterior_draws,
        "maximum_iterations": spec.maximum_iterations,
        "seed": spec.seed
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
    if result["format"] != "marklab.probabilistic_diffeomorphic_registration"
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&request_bytes)
        || result["fit_state"] != "approximate_only"
        || result["claim_status"] != "experimental_synthetic_probabilistic_diffeomorphism"
    {
        return Err(CliError::Backend(
            "probabilistic SVF result identity mismatch".into(),
        ));
    }
    publish_json(&out, &result)
}

fn validate_probabilistic_svf(spec: &ProbabilisticSvfSpec) -> Result<(), CliError> {
    require_identifiers([
        (
            "probabilistic SVF registration fixed frame",
            spec.fixed.frame.as_str(),
        ),
        (
            "probabilistic SVF registration moving frame",
            spec.moving.frame.as_str(),
        ),
    ])?;
    let height = spec.fixed.pixels.len();
    let width = spec.fixed.pixels.first().map(Vec::len).unwrap_or(0);
    let valid_image = |image: &RegistrationImage| {
        image.spacing_um == spec.fixed.spacing_um
            && image
                .spacing_um
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
            && image.pixels.len() == height
            && image
                .pixels
                .iter()
                .all(|row| row.len() == width && row.iter().all(|value| value.is_finite()))
    };
    if !(16..=64).contains(&height)
        || !(16..=64).contains(&width)
        || !valid_image(&spec.fixed)
        || !valid_image(&spec.moving)
        || spec.fixed.frame == spec.moving.frame
        || spec.velocity_family != "constant_translation_svf"
        || !spec.prior_standard_deviation_pixels.is_finite()
        || spec.prior_standard_deviation_pixels <= 0.0
        || !spec.likelihood_noise_standard_deviation.is_finite()
        || spec.likelihood_noise_standard_deviation <= 0.0
        || !(8..=128).contains(&spec.variational_samples)
        || !spec.variational_samples.is_multiple_of(2)
        || !(20..=1_000).contains(&spec.posterior_draws)
        || !(10..=2_000).contains(&spec.maximum_iterations)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "probabilistic SVF requires bounded same-grid images, a constant-translation velocity family, positive prior/noise, antithetic variational samples, and bounded posterior controls"
                .into(),
        ));
    }
    Ok(())
}
