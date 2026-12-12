use marklab_core::backend::is_worker_timeout;
use serde::{de::DeserializeOwned, Serialize};
use std::path::{Path, PathBuf};

use clap::Subcommand;
use marklab_spatial3d::protocol::{
    validate_alpha_complex, validate_clone_models, validate_deformation_biology,
    validate_serial_stack, AdvancedValidationRequest, AdvancedValidationResult, AlphaBackend,
    AlphaComplex3dSpec, AlphaComplexRequest, AlphaComplexResult, CloneModelsRequest,
    CloneModelsResult, CloneModelsSpec, DeformationBiologyRequest, DeformationBiologyResult,
    DeformationBiologySpec, ScipyBackend, SerialStackRequest, SerialStackResult, SerialStackSpec,
    ValidationBackend,
};

use marklab_core::backend::sha256_hex;

use super::topology::{publish_json, read_input};
use crate::cli_error::{into_marklab_error, schema_error, CliError};
use crate::worker_process::{run_python_worker, worker_assets, WorkerAssets, WorkerBackend};
use marklab_core::backend::versions::GUDHI_BACKEND;
use marklab_core::backend::versions::GUDHI_VERSION;
use marklab_core::backend::versions::NUMPY_VERSION;
use marklab_core::backend::versions::PYTHON_VERSION;
use marklab_core::backend::versions::SCIPY_VERSION;

#[derive(Debug, clap::Args)]
pub(crate) struct ModelArgs {
    /// JSON specification containing observations and settings for this analysis.
    #[arg(long)]
    input: PathBuf,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Spatial3dModelCommand {
    /// Reconstruct a serial-section stack with landmark registration uncertainty.
    SerialStack(ModelArgs),
    /// Compute an exact 3-D alpha complex and its persistence diagrams.
    AlphaComplex(ModelArgs),
    /// Separate registration deformation from declared biological change.
    DeformationBiology(ModelArgs),
    /// Fit uncertain clone-location diffusion and clone-niche contrasts.
    CloneModels(ModelArgs),
    /// Run synthetic 3-D, serial-section and clone-model checks.
    ValidateAdvanced {
        /// Random seed for reproducible simulation or inference.
        #[arg(long)]
        seed: u64,
        /// Maximum worker execution time in seconds.
        #[arg(long)]
        timeout_seconds: u64,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
}

pub(crate) fn run_cli(command: Spatial3dModelCommand) -> Result<(), CliError> {
    match command {
        Spatial3dModelCommand::SerialStack(args) => run_serial_stack(args),
        Spatial3dModelCommand::AlphaComplex(args) => run_alpha_complex(args),
        Spatial3dModelCommand::DeformationBiology(args) => run_deformation_biology(args),
        Spatial3dModelCommand::CloneModels(args) => run_clone_models(args),
        Spatial3dModelCommand::ValidateAdvanced {
            seed,
            timeout_seconds,
            out,
        } => run_validate_advanced(seed, timeout_seconds, out),
    }
}

fn read_spec<T: DeserializeOwned>(path: &Path, context: &str) -> Result<T, CliError> {
    let bytes = read_input(path)?;
    serde_json::from_slice(&bytes).map_err(|error| schema_error(context, error))
}

fn scipy_backend(name: &str, assets: &WorkerAssets) -> ScipyBackend {
    ScipyBackend {
        name: name.into(),
        scipy_version: SCIPY_VERSION.into(),
        numpy_version: NUMPY_VERSION.into(),
        python_version: PYTHON_VERSION.into(),
        license: "BSD-3-Clause".into(),
        environment_lock_sha256: assets.environment_lock_sha256.clone(),
        worker_sha256: assets.worker_sha256.clone(),
    }
}

fn publish_checked<R: DeserializeOwned + Serialize>(
    assets: &WorkerAssets,
    request: &impl Serialize,
    timeout_seconds: u64,
    worker_label: &'static str,
    result_label: &str,
    out: &Path,
    validate: impl FnOnce(&R, &str) -> Result<(), &'static str>,
) -> Result<(), CliError> {
    // The worker verifies the digest of these exact sorted-key request bytes.
    let bytes = serde_json::to_vec(&serde_json::to_value(request)?)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &bytes,
        timeout_seconds,
        WorkerBackend::jax_cpu(worker_label),
    )?;
    let result: R =
        serde_json::from_slice(&response).map_err(|error| schema_error(result_label, error))?;
    validate(&result, &sha256_hex(&bytes)).map_err(|message| CliError::Backend(message.into()))?;
    publish_json(out, &serde_json::to_value(&result)?)
}

fn run_validate_advanced(seed: u64, timeout_seconds: u64, out: PathBuf) -> Result<(), CliError> {
    if !is_worker_timeout(timeout_seconds) {
        return Err(CliError::Input(
            "advanced 3-D validation timeout must be between 1 and 3600 seconds".into(),
        ));
    }
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        "marklab_advanced3d_validation_worker.py",
    )?;
    let request = AdvancedValidationRequest {
        format: "marklab.advanced3d_validation_request",
        version: 1,
        backend: ValidationBackend {
            name: "gudhi_numpy_scipy_advanced3d_validation".into(),
            gudhi_version: GUDHI_VERSION.into(),
            scipy_version: SCIPY_VERSION.into(),
            numpy_version: NUMPY_VERSION.into(),
            python_version: PYTHON_VERSION.into(),
            license: "GPLv3_effective_via_CGAL_plus_BSD-3-Clause".into(),
            environment_lock_sha256: assets.environment_lock_sha256.clone(),
            worker_sha256: assets.worker_sha256.clone(),
        },
        seed,
    };
    publish_checked(
        &assets,
        &request,
        timeout_seconds,
        "GUDHI/NumPy/SciPy worker",
        "advanced 3-D validation result",
        &out,
        |result: &AdvancedValidationResult, digest| {
            result.validate_identity(&request.backend, digest)
        },
    )
}

fn run_clone_models(ModelArgs { input, out }: ModelArgs) -> Result<(), CliError> {
    let mut spec: CloneModelsSpec = read_spec(&input, "clone model input")?;
    spec.cells
        .sort_by(|left, right| left.cell_id.cmp(&right.cell_id));
    spec.clone_locations
        .sort_by(|left, right| left.clone_id.cmp(&right.clone_id));
    validate_clone_models(&spec).map_err(CliError::Input)?;
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        "marklab_scipy_clone_models_worker.py",
    )?;
    let request = CloneModelsRequest {
        format: "marklab.scipy_clone_models_request",
        version: 1,
        backend: scipy_backend("scipy_uncertain_clone_models", &assets),
        tree: &spec.tree,
        clone_labels: &spec.clone_labels,
        clone_locations: &spec.clone_locations,
        cells: &spec.cells,
        diffusion_prior: &spec.diffusion_prior,
        posterior_draws: spec.posterior_draws,
        seed: spec.seed,
    };
    publish_checked(
        &assets,
        &request,
        spec.timeout_seconds,
        "SciPy worker",
        "clone model result",
        &out,
        |result: &CloneModelsResult, digest| result.validate_identity(&request.backend, digest),
    )
}

fn run_deformation_biology(ModelArgs { input, out }: ModelArgs) -> Result<(), CliError> {
    let mut spec: DeformationBiologySpec = read_spec(&input, "deformation-biology input")?;
    spec.points
        .sort_by(|left, right| left.point_id.cmp(&right.point_id));
    validate_deformation_biology(&spec).map_err(CliError::Input)?;
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        "marklab_scipy_deformation_biology_worker.py",
    )?;
    let request = DeformationBiologyRequest {
        format: "marklab.scipy_deformation_biology_request",
        version: 1,
        backend: scipy_backend("scipy_rbf_deformation_biology", &assets),
        coordinate_frame: &spec.coordinate_frame,
        points: &spec.points,
        deformation_translation_draws: &spec.deformation_translation_draws,
        change_model: &spec.change_model,
        interpolation: &spec.interpolation,
    };
    publish_checked(
        &assets,
        &request,
        spec.timeout_seconds,
        "SciPy worker",
        "deformation-biology result",
        &out,
        |result: &DeformationBiologyResult, digest| {
            result.validate_identity(&request.backend, digest)
        },
    )
}

fn run_alpha_complex(ModelArgs { input, out }: ModelArgs) -> Result<(), CliError> {
    let mut spec: AlphaComplex3dSpec = read_spec(&input, "3-D alpha input")?;
    spec.points
        .sort_by(|left, right| left.point_id.cmp(&right.point_id));
    validate_alpha_complex(&spec).map_err(CliError::Input)?;
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        "marklab_gudhi_alpha3d_worker.py",
    )?;
    let request = AlphaComplexRequest {
        format: "marklab.gudhi_alpha3d_request",
        version: 1,
        backend: AlphaBackend {
            name: "gudhi_exact_alpha_complex_3d".into(),
            version: GUDHI_BACKEND.into(),
            numpy_version: NUMPY_VERSION.into(),
            python_version: PYTHON_VERSION.into(),
            license: "GPLv3_effective_via_CGAL".into(),
            environment_lock_sha256: assets.environment_lock_sha256.clone(),
            worker_sha256: assets.worker_sha256.clone(),
        },
        coordinate_frame: &spec.coordinate_frame,
        points: &spec.points,
        maximum_squared_alpha_um2: spec.maximum_squared_alpha_um2,
        maximum_homology_dimension: spec.maximum_homology_dimension,
    };
    publish_checked(
        &assets,
        &request,
        spec.timeout_seconds,
        "GUDHI worker",
        "3-D alpha result",
        &out,
        |result: &AlphaComplexResult, digest| result.validate_identity(&request.backend, digest),
    )
}

fn run_serial_stack(ModelArgs { input, out }: ModelArgs) -> Result<(), CliError> {
    let mut spec: SerialStackSpec = read_spec(&input, "serial stack input")?;
    spec.sections
        .sort_by(|left, right| left.z_um.total_cmp(&right.z_um));
    validate_serial_stack(&spec).map_err(CliError::Input)?;
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        "marklab_scipy_serial_stack_worker.py",
    )?;
    let request = SerialStackRequest {
        format: "marklab.scipy_serial_stack_request",
        version: 1,
        backend: scipy_backend("scipy_gaussian_landmark_stack", &assets),
        stack_id: &spec.stack_id,
        coordinate_unit: &spec.coordinate_unit,
        sections: &spec.sections,
        reference_section_id: &spec.reference_section_id,
        landmark_noise_standard_deviation_um: spec.landmark_noise_standard_deviation_um,
        posterior_draws: spec.posterior_draws,
        seed: spec.seed,
    };
    publish_checked(
        &assets,
        &request,
        spec.timeout_seconds,
        "SciPy worker",
        "serial stack result",
        &out,
        |result: &SerialStackResult, digest| result.validate_identity(&request.backend, digest),
    )
}

pub(crate) fn execute(command: Spatial3dModelCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
