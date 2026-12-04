use marklab_bayes::is_worker_timeout;
use std::{collections::HashSet, path::PathBuf};

use super::super::topology::{publish_json, read_input};
use super::schema::SpatialMatrixFactorSpec;
use super::{check_feature_matrix, worker_assets};
use crate::cli_error::CliError;
use crate::worker_process::{round_trip, WorkerBackend};
use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_bayes::backend_versions::SCIPY_BACKEND;

pub(super) fn run_spatial_matrix_factor(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let mut spec: SpatialMatrixFactorSpec = serde_json::from_slice(&bytes)?;
    spec.rows
        .sort_by(|left, right| left.entity_id.cmp(&right.entity_id));
    spec.graph
        .edges
        .sort_by(|left, right| (&left.left, &left.right).cmp(&(&right.left, &right.right)));
    validate_spatial_matrix_factor(&spec)?;
    let assets = worker_assets::load("marklab_scipy_spatial_matrix_factor_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.scipy_spatial_matrix_factor_request",
        "version": 1,
        "backend": {
            "name": "scipy_l_bfgs_laplace",
            "version": SCIPY_BACKEND,
            "numpy_version": NUMPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "matrix_id": spec.matrix_id,
        "entity_level": spec.entity_level,
        "likelihood": spec.likelihood,
        "feature_names": spec.feature_names,
        "rows": spec.rows,
        "graph": spec.graph,
        "factors": spec.factors,
        "spatial_precision": spec.spatial_precision,
        "diagonal_epsilon": spec.diagonal_epsilon,
        "loading_precision": spec.loading_precision,
        "noise_standard_deviation": spec.noise_standard_deviation,
        "maximum_iterations": spec.maximum_iterations,
        "seed": spec.seed
    });
    let result = round_trip(
        &assets,
        &request,
        spec.timeout_seconds,
        WorkerBackend::jax_cpu("SciPy worker"),
        "spatial matrix factor result identity mismatch",
        |result| {
            result["format"] == "marklab.spatial_bayesian_matrix_factorization"
                && result["fit_state"] == "approximate_only"
                && result["claim_status"] == "experimental_synthetic_spatial_matrix_factorization"
        },
    )?;
    publish_json(&out, &result)
}

fn validate_spatial_matrix_factor(spec: &SpatialMatrixFactorSpec) -> Result<(), CliError> {
    let usable_matrix = check_feature_matrix(
        "spatial matrix factor",
        [
            ("spatial matrix factor matrix_id", spec.matrix_id.as_str()),
            (
                "spatial matrix factor graph_id",
                spec.graph.graph_id.as_str(),
            ),
        ],
        &spec.feature_names,
        &spec.rows,
        [],
    )?;
    let feature_count = spec.feature_names.len();
    let entities = spec
        .rows
        .iter()
        .map(|row| row.entity_id.as_str())
        .collect::<HashSet<_>>();
    let mut edge_keys = HashSet::new();
    let mut incident = HashSet::new();
    let valid_edges = spec.graph.edges.iter().all(|edge| {
        let valid = edge.left < edge.right
            && entities.contains(edge.left.as_str())
            && entities.contains(edge.right.as_str())
            && edge.weight.is_finite()
            && edge.weight > 0.0
            && edge_keys.insert((edge.left.as_str(), edge.right.as_str()));
        if valid {
            incident.insert(edge.left.as_str());
            incident.insert(edge.right.as_str());
        }
        valid
    });
    let total_parameters = (spec.rows.len() + feature_count).saturating_mul(spec.factors);
    if spec.entity_level != "region"
        || spec.likelihood != "gaussian"
        || !(2..=64).contains(&feature_count)
        || !(8..=256).contains(&spec.rows.len())
        || !usable_matrix
        || spec.graph.normalization != "unnormalized_laplacian"
        || spec.graph.edges.is_empty()
        || !valid_edges
        || incident.len() != spec.rows.len()
        || !(1..=feature_count.min(spec.rows.len() - 1)).contains(&spec.factors)
        || total_parameters > 512
        || !spec.spatial_precision.is_finite()
        || spec.spatial_precision <= 0.0
        || !spec.diagonal_epsilon.is_finite()
        || spec.diagonal_epsilon <= 0.0
        || !spec.loading_precision.is_finite()
        || spec.loading_precision <= 0.0
        || !spec.noise_standard_deviation.is_finite()
        || spec.noise_standard_deviation <= 0.0
        || !(10..=10_000).contains(&spec.maximum_iterations)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "spatial matrix factorization requires a bounded region Gaussian matrix, canonical positive graph edges covering every entity, masked evaluation values, and positive Laplace controls"
                .into(),
        ));
    }
    Ok(())
}
