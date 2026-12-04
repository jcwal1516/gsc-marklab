use marklab_bayes::is_worker_timeout;
use std::{collections::HashSet, path::PathBuf};

use marklab_topology::sha256_hex;

use super::super::topology::{publish_json, read_input};
use super::schema::{DropoutRobustSpec, JointPathologySpec};
use super::{require_identifiers, worker_assets, MAXIMUM_PATIENT_ROWS};
use crate::cli_error::CliError;
use crate::worker_process::{run_python_worker, WorkerBackend};
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_bayes::backend_versions::SCIPY_VERSION;

pub(super) fn run_joint_pathology(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let mut spec: JointPathologySpec = serde_json::from_slice(&bytes)?;
    spec.patients.sort();
    spec.regions
        .sort_by(|left, right| left.region_id.cmp(&right.region_id));
    spec.region_observations
        .sort_by(|left, right| left.region_id.cmp(&right.region_id));
    spec.patient_outcomes
        .sort_by(|left, right| left.patient_id.cmp(&right.patient_id));
    validate_joint_pathology(&spec)?;
    let assets = worker_assets::load("marklab_jax_joint_pathology_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.jax_joint_pathology_request",
        "version": 1,
        "backend": {
            "name": "jax_scipy_l_bfgs_laplace",
            "jax_version": JAX_VERSION,
            "scipy_version": SCIPY_VERSION,
            "numpy_version": NUMPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "Apache-2.0_plus_BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "project_id": spec.project_id,
        "patients": spec.patients,
        "regions": spec.regions,
        "region_observations": spec.region_observations,
        "patient_outcomes": spec.patient_outcomes,
        "model_spec": spec.model_spec,
        "inference_plan": spec.inference_plan,
        "region_latent_standard_deviation": spec.region_latent_standard_deviation,
        "gaussian_noise_standard_deviation": spec.gaussian_noise_standard_deviation,
        "parameter_precision": spec.parameter_precision,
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
    if result["format"] != "marklab.joint_pathology_model_fit"
        || result["model_ir"]["format"] != "marklab.joint_pathology_model_ir"
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&request_bytes)
        || result["fit_state"] != "approximate_only"
        || result["claim_status"] != "experimental_synthetic_joint_pathology_model"
    {
        return Err(CliError::Backend(
            "joint pathology result identity mismatch".into(),
        ));
    }
    publish_json(&out, &result)
}

fn validate_joint_pathology(spec: &JointPathologySpec) -> Result<(), CliError> {
    require_identifiers(
        std::iter::once(("joint pathology project_id", spec.project_id.as_str()))
            .chain(
                spec.patients
                    .iter()
                    .map(|patient| ("joint pathology patient id", patient.as_str())),
            )
            .chain(
                spec.regions
                    .iter()
                    .map(|region| ("joint pathology region_id", region.region_id.as_str())),
            )
            .chain(
                [
                    &spec.model_spec.morphology,
                    &spec.model_spec.ihc,
                    &spec.model_spec.omics,
                    &spec.model_spec.clone,
                    &spec.model_spec.clinical,
                ]
                .into_iter()
                .flat_map(|block| &block.feature_names)
                .map(|name| ("joint pathology feature name", name.as_str())),
            ),
    )?;
    let mut patients = HashSet::new();
    let valid_patients = spec
        .patients
        .iter()
        .all(|patient| patients.insert(patient.as_str()));
    let mut regions = HashSet::new();
    let valid_regions = spec.regions.iter().all(|region| {
        regions.insert(region.region_id.as_str()) && patients.contains(region.patient_id.as_str())
    });
    let mut observed_regions = HashSet::new();
    let valid_region_observations = spec.region_observations.iter().all(|observation| {
        regions.contains(observation.region_id.as_str())
            && observed_regions.insert(observation.region_id.as_str())
            && observation.morphology.len() == spec.model_spec.morphology.feature_names.len()
            && observation.ihc.len() == spec.model_spec.ihc.feature_names.len()
            && observation.omics_counts.len() == spec.model_spec.omics.feature_names.len()
            && observation
                .morphology
                .iter()
                .chain(&observation.ihc)
                .all(|value| value.is_finite())
            && observation.library_size.is_finite()
            && observation.library_size > 0.0
            && observation.clone_label <= 1
    });
    let mut outcome_patients = HashSet::new();
    let valid_outcomes = spec.patient_outcomes.iter().all(|outcome| {
        patients.contains(outcome.patient_id.as_str())
            && outcome_patients.insert(outcome.patient_id.as_str())
            && outcome.value.is_finite()
    });
    let blocks = [
        (&spec.model_spec.morphology, "gaussian"),
        (&spec.model_spec.ihc, "gaussian"),
        (&spec.model_spec.omics, "poisson"),
        (&spec.model_spec.clone, "bernoulli"),
        (&spec.model_spec.clinical, "gaussian"),
    ];
    let valid_blocks = blocks.iter().all(|(block, likelihood)| {
        let mut names = HashSet::new();
        block.measurement_status == "measured"
            && block.likelihood == *likelihood
            && !block.feature_names.is_empty()
            && block.feature_names.len() <= 32
            && block
                .feature_names
                .iter()
                .all(|name| names.insert(name.as_str()))
    }) && spec.model_spec.clone.feature_names.len() == 1
        && spec.model_spec.clinical.feature_names.len() == 1;
    if !(4..=64).contains(&spec.patients.len())
        || !valid_patients
        || !(spec.patients.len()..=256).contains(&spec.regions.len())
        || !valid_regions
        || spec.region_observations.len() != spec.regions.len()
        || !valid_region_observations
        || observed_regions.len() != regions.len()
        || spec.patient_outcomes.len() != spec.patients.len()
        || !valid_outcomes
        || outcome_patients.len() != patients.len()
        || spec
            .patient_outcomes
            .iter()
            .filter(|outcome| outcome.observed)
            .count()
            < 3
        || !spec
            .patient_outcomes
            .iter()
            .any(|outcome| !outcome.observed)
        || !valid_blocks
        || spec.inference_plan != "laplace"
        || !spec.region_latent_standard_deviation.is_finite()
        || spec.region_latent_standard_deviation <= 0.0
        || !spec.gaussian_noise_standard_deviation.is_finite()
        || spec.gaussian_noise_standard_deviation <= 0.0
        || !spec.parameter_precision.is_finite()
        || spec.parameter_precision <= 0.0
        || !(10..=10_000).contains(&spec.maximum_iterations)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "joint pathology requires complete patient-region ownership, five measured typed likelihood blocks, masked patient outcomes, and bounded Laplace controls"
                .into(),
        ));
    }
    Ok(())
}

pub(super) fn run_dropout_robust(input: PathBuf, out: PathBuf) -> Result<(), CliError> {
    let bytes = read_input(&input)?;
    let mut spec: DropoutRobustSpec = serde_json::from_slice(&bytes)?;
    spec.rows
        .sort_by(|left, right| left.entity_id.cmp(&right.entity_id));
    spec.dropout_patterns
        .sort_by(|left, right| left.pattern_id.cmp(&right.pattern_id));
    spec.required_anchor_modalities.sort();
    validate_dropout_robust(&spec)?;
    let assets = worker_assets::load("marklab_jax_modality_dropout_worker.py")?;
    let request = serde_json::json!({
        "format": "marklab.jax_modality_dropout_request",
        "version": 1,
        "backend": {
            "name": "jax_scipy_predictive_objective",
            "jax_version": JAX_VERSION,
            "scipy_version": SCIPY_VERSION,
            "numpy_version": NUMPY_VERSION,
            "python_version": PYTHON_VERSION,
            "license": "Apache-2.0_plus_BSD-3-Clause",
            "environment_lock_sha256": assets.environment_lock_sha256,
            "worker_sha256": assets.worker_sha256
        },
        "design": spec.design,
        "rows": spec.rows,
        "latent_dimensions": spec.latent_dimensions,
        "dropout_patterns": spec.dropout_patterns,
        "required_anchor_modalities": spec.required_anchor_modalities,
        "consistency_weight": spec.consistency_weight,
        "parameter_precision": spec.parameter_precision,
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
    if result["format"] != "marklab.modality_robust_inference_model"
        || result["backend"] != request["backend"]
        || result["request_sha256"] != sha256_hex(&request_bytes)
        || result["fit_state"] != "approximate_only"
        || result["claim_status"] != "experimental_synthetic_modality_dropout_robustness"
    {
        return Err(CliError::Backend(
            "modality dropout result identity mismatch".into(),
        ));
    }
    publish_json(&out, &result)
}

fn validate_dropout_robust(spec: &DropoutRobustSpec) -> Result<(), CliError> {
    require_identifiers(
        spec.design
            .modalities
            .iter()
            .map(|modality| ("dropout design modality id", modality.id.as_str()))
            .chain(
                spec.design
                    .modalities
                    .iter()
                    .flat_map(|modality| &modality.feature_names)
                    .map(|feature| ("dropout design feature name", feature.as_str())),
            )
            .chain(
                spec.rows
                    .iter()
                    .map(|row| ("dropout row entity_id", row.entity_id.as_str())),
            )
            .chain(
                spec.dropout_patterns
                    .iter()
                    .map(|pattern| ("dropout pattern_id", pattern.pattern_id.as_str())),
            ),
    )?;
    let train_count = spec.rows.iter().filter(|row| row.split == "train").count();
    let test_count = spec.rows.iter().filter(|row| row.split == "test").count();
    let mut modality_ids = HashSet::new();
    let valid_modalities = spec.design.modalities.iter().all(|modality| {
        let mut features = HashSet::new();
        modality_ids.insert(modality.id.as_str())
            && modality.measurement_status == "measured"
            && modality.likelihood == "gaussian"
            && (1..=64).contains(&modality.feature_names.len())
            && modality
                .feature_names
                .iter()
                .all(|feature| features.insert(feature.as_str()))
    });
    let mut entities = HashSet::new();
    let valid_rows = spec.rows.iter().all(|row| {
        entities.insert(row.entity_id.as_str())
            && matches!(row.split.as_str(), "train" | "test")
            && row.views.len() == spec.design.modalities.len()
            && row
                .views
                .iter()
                .zip(&spec.design.modalities)
                .all(|(view, modality)| {
                    view.values.len() == modality.feature_names.len()
                        && view.values.iter().all(|value| value.is_finite())
                })
    });
    let anchors = spec
        .required_anchor_modalities
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let valid_anchors = !anchors.is_empty()
        && anchors.len() == spec.required_anchor_modalities.len()
        && anchors.iter().all(|anchor| modality_ids.contains(anchor));
    let mut pattern_ids = HashSet::new();
    let valid_patterns = spec.dropout_patterns.iter().all(|pattern| {
        let retained = pattern
            .retained_modalities
            .iter()
            .map(String::as_str)
            .collect::<HashSet<_>>();
        pattern_ids.insert(pattern.pattern_id.as_str())
            && !retained.is_empty()
            && retained.len() == pattern.retained_modalities.len()
            && retained.len() < spec.design.modalities.len()
            && retained.iter().all(|id| modality_ids.contains(id))
            && retained.iter().any(|id| anchors.contains(id))
            && pattern.probability.is_finite()
            && pattern.probability > 0.0
    });
    let probability_sum = spec
        .dropout_patterns
        .iter()
        .map(|pattern| pattern.probability)
        .sum::<f64>();
    let maximum_latent = spec
        .design
        .modalities
        .iter()
        .map(|modality| modality.feature_names.len())
        .min()
        .unwrap_or(0);
    if spec.design.entity_level != "patient"
        || spec.design.missingness_assumption != "structurally_absent_or_mar"
        || spec.design.coordinate_frame.is_some()
        || !(2..=8).contains(&spec.design.modalities.len())
        || !valid_modalities
        || !valid_rows
        || spec.rows.len() > MAXIMUM_PATIENT_ROWS
        || train_count < 12
        || test_count < 4
        || !(1..=maximum_latent).contains(&spec.latent_dimensions)
        || !(1..=32).contains(&spec.dropout_patterns.len())
        || !valid_anchors
        || !valid_patterns
        || (probability_sum - 1.0).abs() > 1e-12
        || !spec.consistency_weight.is_finite()
        || spec.consistency_weight < 0.0
        || !spec.parameter_precision.is_finite()
        || spec.parameter_precision <= 0.0
        || !(10..=10_000).contains(&spec.maximum_iterations)
        || !is_worker_timeout(spec.timeout_seconds)
    {
        return Err(CliError::Input(
            "modality dropout requires measured patient Gaussian views, isolated train/test rows, normalized anchor-preserving missing-view patterns, and bounded optimization controls"
                .into(),
        ));
    }
    Ok(())
}
