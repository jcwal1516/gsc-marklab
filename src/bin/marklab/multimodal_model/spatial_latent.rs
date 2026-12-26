//! Align signs only after R-hat. Opposite-sign chains must register as nonconverged.

use marklab_bayes::is_worker_timeout;
use std::{collections::HashSet, path::PathBuf};

use super::super::topology::{publish_json, read_input};
use super::schema::{SpatialLatentFactorSpec, SpatialLatentField};
use super::{check_feature_matrix, position_key};
use crate::cli_error::CliError;
use crate::worker_process::{installed_worker, round_trip, WorkerBackend};
use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;

pub(super) fn run_spatial_latent_factor(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let mut spec: SpatialLatentFactorSpec = serde_json::from_slice(&bytes)?;
    spec.rows
        .sort_by(|left, right| left.entity_id.cmp(&right.entity_id));
    validate_spatial_latent_factor(&spec)?;
    let assets = installed_worker("marklab_pymc_spatial_latent_factor_worker.py")?;
    let mut request = serde_json::json!({
        "format": "marklab.pymc_spatial_latent_factor_request",
        "version": 1,
        "backend": {
            "name": "pymc",
            "version": "pymc-6.3.0",
            "pytensor_version": "3.2.4",
            "numpy_version": NUMPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "Apache-2.0_plus_BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "matrix_id": spec.matrix_id,
        "entity_level": spec.entity_level,
        "coordinate_frame": spec.coordinate_frame,
        "likelihood": spec.likelihood,
        "feature_names": spec.feature_names,
        "rows": spec.rows,
        "factors": spec.factors,
        "matern_nu": spec.matern_nu,
        "length_scale_prior_um": spec.length_scale_prior_um,
        "noise_standard_deviation": spec.noise_standard_deviation,
        "warmup": spec.warmup,
        "samples": spec.samples,
        "target_accept": spec.target_accept,
        "seed": spec.seed
    });
    // Only an SPDE request carries the field, so dense-GP request bytes are unchanged.
    if let Some(field) = &spec.latent_field {
        request["latent_field"] = serde_json::to_value(field)?;
    }
    let result = round_trip(
        &assets,
        &request,
        spec.timeout_seconds,
        WorkerBackend::jax_cpu("PyMC worker"),
        "spatial latent factor result identity mismatch",
        |result| {
            result["format"] == "marklab.spatial_latent_factor_model"
                && matches!(
                    result["fit_state"].as_str(),
                    Some("complete" | "nonconverged")
                )
        },
    )?;
    publish_json(&out, &result)
}

fn validate_spatial_latent_factor(spec: &SpatialLatentFactorSpec) -> Result<(), CliError> {
    let usable_matrix = check_feature_matrix(
        "spatial latent factor",
        [
            ("spatial latent factor matrix_id", spec.matrix_id.as_str()),
            (
                "spatial latent factor coordinate_frame",
                spec.coordinate_frame.as_str(),
            ),
        ],
        &spec.feature_names,
        &spec.rows,
        [],
    )?;
    let mut coordinates = HashSet::new();
    let unique_positions = spec.rows.iter().all(|row| {
        row.coordinates_um.iter().all(|value| value.is_finite())
            && coordinates.insert(position_key(row.coordinates_um))
    });
    if spec.entity_level != "region"
        || spec.likelihood != "gaussian"
        || !(2..=16).contains(&spec.feature_names.len())
        || !(8..=64).contains(&spec.rows.len())
        || !usable_matrix
        || !unique_positions
        || spec.factors != 1
        || !valid_latent_field(spec)
        || !spec.length_scale_prior_um.is_finite()
        || spec.length_scale_prior_um <= 0.0
        || !spec.noise_standard_deviation.is_finite()
        || spec.noise_standard_deviation <= 0.0
        || !(20..=2_000).contains(&spec.warmup)
        || !(20..=2_000).contains(&spec.samples)
        || !spec.target_accept.is_finite()
        || !(0.8..1.0).contains(&spec.target_accept)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "spatial latent factors require unique finite region coordinates, a bounded Gaussian matrix with masked evaluation entries, one Matern-3/2 factor (or an SPDE factor with matern_nu 1, mesh resolution 4-24 and a finite nonnegative extension), and bounded NUTS controls"
                .into(),
        ));
    }
    Ok(())
}

fn valid_latent_field(spec: &SpatialLatentFactorSpec) -> bool {
    match &spec.latent_field {
        None => spec.matern_nu == 1.5,
        Some(SpatialLatentField::SpdeAlphaTwo {
            mesh_resolution,
            mesh_extension_um,
        }) => {
            spec.matern_nu == 1.0
                && (4..=24).contains(mesh_resolution)
                && mesh_extension_um.is_finite()
                && *mesh_extension_um >= 0.0
        }
    }
}
