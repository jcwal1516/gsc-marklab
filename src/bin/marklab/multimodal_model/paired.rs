use marklab_bayes::is_worker_timeout;
use std::{collections::HashSet, path::PathBuf};

use marklab_topology::sha256_hex;

use super::super::topology::{publish_json, read_input};
use super::schema::{
    BayesianPccaSpec, PairedMultimodalDesign, PairedMultimodalRow, ProbabilisticCcaSpec,
};
use super::{require_identifiers, worker_assets, MAXIMUM_PATIENT_ROWS};
use crate::cli_error::CliError;
use crate::worker_process::{run_python_worker, WorkerBackend};
use marklab_bayes::backend_versions::NUMPY_SCIPY_BACKEND;
use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_bayes::backend_versions::SCIPY_VERSION;
use marklab_bayes::backend_versions::{JAX_VERSION, NUMPYRO_VERSION};

pub(super) fn run_bayesian_pcca(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let mut spec: BayesianPccaSpec = serde_json::from_slice(&bytes)?;
    spec.rows
        .sort_by(|left, right| left.entity_id.cmp(&right.entity_id));
    validate_paired(
        &spec.design,
        &spec.rows,
        spec.latent_dimensions,
        true,
        "multimodal design requires paired measured patient Gaussian modalities, train/test rows, and valid dimensions",
        "multimodal feature names must be unique exact strings within each modality",
    )?;
    if spec.latent_dimensions != 1
        || spec.priors != "cca_zoo_standard_normal_loadings_log_noise"
        || !(20..=10_000).contains(&spec.warmup)
        || !(20..=10_000).contains(&spec.samples)
        || !spec.target_accept.is_finite()
        || !(0.8..1.0).contains(&spec.target_accept)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "Bayesian pCCA requires pinned priors, one factor, bounded draws, target acceptance, and timeout"
                .into(),
        ));
    }
    let assets = worker_assets::load("marklab_ccazoo_bayesian_pcca_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.ccazoo_bayesian_pcca_request",
        "version": 1,
        "backend": {
            "name": "cca_zoo_numpyro_jax",
            "cca_zoo_version": "3.0.0",
            "numpyro_version": NUMPYRO_VERSION,
            "jax_version": JAX_VERSION,
            "numpy_version": NUMPY_VERSION,
            "scipy_version": SCIPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "MIT_plus_Apache-2.0_plus_BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "design": spec.design,
        "rows": spec.rows,
        "latent_dimensions": spec.latent_dimensions,
        "priors": spec.priors,
        "warmup": spec.warmup,
        "samples": spec.samples,
        "target_accept": spec.target_accept,
        "seed": spec.seed
    });
    let request_bytes = serde_json::to_vec(&request)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &request_bytes,
        spec.timeout_seconds,
        WorkerBackend::jax_cpu("CCA-Zoo/NumPyro worker"),
    )?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["format"] != "marklab.bayesian_pcca"
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&request_bytes)
        || result["design"]["validation_status"] != "passed"
        || !matches!(
            result["claim_status"].as_str(),
            Some("experimental_synthetic_bayesian_pcca")
                | Some("unsupported_for_claim_nonconverged")
        )
    {
        return Err(CliError::Backend(
            "Bayesian pCCA result identity mismatch".into(),
        ));
    }
    publish_json(&out, &result)
}

pub(super) fn run_pcca(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let mut spec: ProbabilisticCcaSpec = serde_json::from_slice(&bytes)?;
    spec.rows
        .sort_by(|left, right| left.entity_id.cmp(&right.entity_id));
    validate_pcca(&spec)?;
    let assets = worker_assets::load("marklab_scipy_pcca_em_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.scipy_pcca_em_request",
        "version": 1,
        "backend": {
            "name": "numpy_scipy",
            "version": NUMPY_SCIPY_BACKEND,
            "python_version": PYTHON_VERSION,
            "license": "BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "design": spec.design,
        "rows": spec.rows,
        "latent_dimensions": spec.latent_dimensions,
        "regularization": spec.regularization,
        "noise_floor": spec.noise_floor,
        "maximum_iterations": spec.maximum_iterations,
        "convergence_tolerance": spec.convergence_tolerance
    });
    let request_bytes = serde_json::to_vec(&request)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &request_bytes,
        spec.timeout_seconds,
        WorkerBackend::jax_cpu("NumPy/SciPy worker"),
    )?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["format"] != "marklab.probabilistic_cca"
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&request_bytes)
        || result["design"]["validation_status"] != "passed"
        || result["claim_status"] != "experimental_synthetic_paired_gaussian_pcca"
    {
        return Err(CliError::Backend(
            "probabilistic CCA result identity mismatch".into(),
        ));
    }
    publish_json(&out, &result)
}

fn validate_pcca(spec: &ProbabilisticCcaSpec) -> Result<(), CliError> {
    let valid_controls = spec.regularization.is_finite()
        && spec.regularization >= 0.0
        && spec.noise_floor.is_finite()
        && spec.noise_floor > 0.0
        && (2..=10_000).contains(&spec.maximum_iterations)
        && spec.convergence_tolerance.is_finite()
        && spec.convergence_tolerance > 0.0
        && is_worker_timeout(spec.timeout_seconds);
    validate_paired(
        &spec.design,
        &spec.rows,
        spec.latent_dimensions,
        valid_controls,
        "pCCA requires valid paired measured patient Gaussian modalities, train/test rows, dimensions, and numerical controls",
        "pCCA feature names must be unique exact strings within each modality",
    )
}

/// Check a paired design, its rows and the latent dimension. `valid_controls` carries the
/// command's own numerical controls, which are reported with the design; feature names are
/// reported after it, with their own message.
fn validate_paired(
    design: &PairedMultimodalDesign,
    rows: &[PairedMultimodalRow],
    latent_dimensions: usize,
    valid_controls: bool,
    design_message: &str,
    feature_message: &str,
) -> Result<(), CliError> {
    require_identifiers(
        [
            ("paired design modality_x id", design.modality_x.id.as_str()),
            ("paired design modality_y id", design.modality_y.id.as_str()),
        ]
        .into_iter()
        .chain(
            design
                .coordinate_frame
                .iter()
                .map(|frame| ("paired design coordinate_frame", frame.as_str())),
        )
        .chain(
            rows.iter()
                .map(|row| ("paired row entity_id", row.entity_id.as_str())),
        ),
    )?;
    let dx = design.modality_x.feature_names.len();
    let dy = design.modality_y.feature_names.len();
    let valid_design = design.entity_level == "patient"
        && design.modality_x.id != design.modality_y.id
        && design.modality_x.measurement_status == "measured"
        && design.modality_y.measurement_status == "measured"
        && design.modality_x.likelihood == "gaussian"
        && design.modality_y.likelihood == "gaussian"
        && design.missingness_assumption == "complete_paired_rows";
    let train_count = rows.iter().filter(|row| row.split == "train").count();
    let test_count = rows.iter().filter(|row| row.split == "test").count();
    let mut entity_ids = HashSet::new();
    if !valid_design
        || !(1..=32).contains(&dx)
        || !(1..=32).contains(&dy)
        || rows.len() < 9
        || rows.len() > MAXIMUM_PATIENT_ROWS
        || train_count < 8
        || test_count == 0
        || !(1..=dx.min(dy)).contains(&latent_dimensions)
        || !valid_controls
        || rows.iter().any(|row| {
            !entity_ids.insert(row.entity_id.as_str())
                || !matches!(row.split.as_str(), "train" | "test")
                || row.x.len() != dx
                || row.y.len() != dy
                || row.x.iter().chain(&row.y).any(|value| !value.is_finite())
        })
    {
        return Err(CliError::Input(design_message.into()));
    }
    for (subject, names) in [
        (
            "paired design modality_x feature name",
            &design.modality_x.feature_names,
        ),
        (
            "paired design modality_y feature name",
            &design.modality_y.feature_names,
        ),
    ] {
        require_identifiers(names.iter().map(|name| (subject, name.as_str())))?;
        let mut unique = HashSet::new();
        if !names.iter().all(|name| unique.insert(name.as_str())) {
            return Err(CliError::Input(feature_message.into()));
        }
    }
    Ok(())
}
