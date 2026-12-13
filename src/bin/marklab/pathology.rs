use std::path::PathBuf;

use clap::Subcommand;
use marklab::pathology::{
    analyze_pathology_architecture, analyze_pathology_composition, analyze_pathology_maps,
    publish_pathology_architecture, publish_pathology_composition, publish_pathology_maps,
};
use marklab::pathology::{analyze_pathology_scan, publish_pathology_scan};
use marklab::pathology::{analyze_pathology_spatial_study, publish_pathology_spatial_study};
use marklab_bayes::backend_versions;

use crate::worker_process::{run_python_worker, worker_assets, WorkerBackend};

// The library's own architecture ceilings, compiled into the CLI so both enforce one rule.
#[allow(dead_code)]
#[path = "../../pathology_architecture/host_memory.rs"]
mod host_memory;

#[derive(Subcommand)]
pub(crate) enum PathologyCommand {
    /// Match physical assay footprints, compare reference geometry, or evaluate regional fingerprints.
    RegionalAssay {
        /// JSON recipe; see docs/regional-assay.md.
        #[arg(long)]
        recipe: PathBuf,
        /// New JSON result file.
        #[arg(long)]
        out: PathBuf,
    },
    /// Search for binary phenotype enrichment across declared centers and radii.
    Scan {
        /// Declared analysis recipe.
        #[arg(long)]
        recipe: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Context-conditioned spatial curves and area-weighted patient comparison.
    SpatialStudy {
        /// Declared analysis recipe.
        #[arg(long)]
        recipe: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare patient composition and density, with tile-size/offset sensitivity.
    Composition {
        /// Declared analysis recipe.
        #[arg(long)]
        recipe: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compute structure-relative densities, phenotype neighborhoods and local Moran maps.
    Maps {
        /// Strict version-one JSON recipe; see docs/pathology-maps.md.
        #[arg(long)]
        recipe: PathBuf,
        /// New or empty output directory for results, overlays and report.
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure epithelial architecture in distance bands from a derived invasive front.
    Architecture {
        /// Strict version-one JSON recipe; see docs/pathology-architecture.md.
        #[arg(long)]
        recipe: PathBuf,
        /// New or empty output directory for results, tables, overlays and report.
        #[arg(long)]
        out: PathBuf,
    },
}

pub(crate) fn run(command: PathologyCommand) -> marklab::Result<()> {
    let (recipe, out) = match &command {
        PathologyCommand::Maps { recipe, out }
        | PathologyCommand::Architecture { recipe, out }
        | PathologyCommand::Composition { recipe, out }
        | PathologyCommand::SpatialStudy { recipe, out } => (recipe, out),
        PathologyCommand::Scan { recipe, out }
        | PathologyCommand::RegionalAssay { recipe, out } => (recipe, out),
    };
    let (maximum_bytes, message) = match &command {
        PathologyCommand::Architecture { .. } => {
            let maximum = host_memory::admitted_resources().recipe_bytes;
            (
                maximum,
                format!("pathology architecture recipe must be a regular file of at most {maximum} bytes on this host"),
            )
        }
        PathologyCommand::RegionalAssay { .. } => (
            16 * 1024 * 1024,
            "regional assay recipe must be a regular file of at most 16 MiB".into(),
        ),
        _ => (
            64 * 1024 * 1024,
            "pathology recipe must be a regular file of at most 64 MiB".to_owned(),
        ),
    };
    let bytes = super::bayes::read_regular_file(recipe, maximum_bytes, &message)
        .map_err(super::bayes::into_marklab_error)?;
    match command {
        PathologyCommand::RegionalAssay { .. } => {
            regional_assay(&bytes, out).map_err(super::cli_error::into_marklab_error)
        }
        PathologyCommand::Scan { .. } => {
            publish_pathology_scan(&analyze_pathology_scan(&bytes)?, out)
        }
        PathologyCommand::SpatialStudy { .. } => {
            publish_pathology_spatial_study(&analyze_pathology_spatial_study(&bytes)?, out)
        }
        PathologyCommand::Maps { .. } => {
            publish_pathology_maps(&analyze_pathology_maps(&bytes)?, out)
        }
        PathologyCommand::Architecture { .. } => {
            publish_pathology_architecture(&analyze_pathology_architecture(&bytes)?, out)
        }
        PathologyCommand::Composition { .. } => {
            publish_pathology_composition(&analyze_pathology_composition(&bytes)?, out)
        }
    }
}

const REGIONAL_ASSAY_WORKER: &str = "marklab_regional_assay_worker.py";
const REGIONAL_ASSAY_BACKEND: WorkerBackend = WorkerBackend::jax_cpu("SciPy/Shapely worker");

fn regional_assay(bytes: &[u8], out: &std::path::Path) -> Result<(), super::cli_error::CliError> {
    use super::cli_error::CliError;
    let spec: serde_json::Value = serde_json::from_slice(bytes)?;
    let assets = worker_assets(
        &marklab::backend::python_backend_assets_root()?,
        REGIONAL_ASSAY_WORKER,
    )?;
    let backend = serde_json::json!({
        "name": "scipy",
        "version": backend_versions::SCIPY_VERSION,
        "python_version": backend_versions::PYTHON_VERSION,
        "environment_lock_sha256": assets.environment_lock_sha256,
        "worker_sha256": assets.worker_sha256,
    });
    let request = regional_assay_request(&backend, bytes)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &request,
        300,
        REGIONAL_ASSAY_BACKEND,
    )?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["format"] != "marklab.regional_assay"
        || result["version"] != 1
        || result["claim_status"] != "research_only"
        || result["operation"] != spec["operation"]
        || result["backend"] != backend
        || result["request_sha256"] != marklab_bayes::sha256_hex(&request)
    {
        return Err(CliError::Backend(
            "regional assay response identity mismatch".into(),
        ));
    }
    super::topology::publish_json(out, &result)
}

/// The worker request: the backend block and the recipe bytes exactly as read, so the worker
/// still sees, and refuses, a recipe with duplicate fields. `recipe` is valid JSON.
fn regional_assay_request(
    backend: &serde_json::Value,
    recipe: &[u8],
) -> Result<Vec<u8>, super::cli_error::CliError> {
    let mut request = Vec::with_capacity(recipe.len() + 512);
    request
        .extend_from_slice(br#"{"format":"marklab.regional_assay_request","version":1,"backend":"#);
    serde_json::to_writer(&mut request, backend)?;
    request.extend_from_slice(br#","recipe":"#);
    request.extend_from_slice(recipe);
    request.push(b'}');
    Ok(request)
}
