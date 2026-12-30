use std::path::PathBuf;

use clap::Args;
use marklab_bayes::{
    sha256_hex, GaussianCrossedNestedHierarchySpec, GaussianCrossedNestedHierarchyWorkerRequest,
    GaussianCrossedNestedInputIdentity, GaussianCrossedNestedObservation,
    GaussianCrossedNestedWorkerResult,
};
use serde::Deserialize;

use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError, NutsArgs};

#[derive(Debug, Args)]
pub(crate) struct Options {
    /// CSV with patient_id, slide_id, roi_id, batch_id, cohort_id, exposure and outcome columns.
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(crate) intercept_prior_sd: f64,
    /// Prior scale for slope.
    #[arg(long)]
    pub(crate) slope_prior_sd: f64,
    /// Half-normal prior scale for every component SD, including residual SD.
    #[arg(long)]
    pub(crate) component_prior_sd: f64,
    #[command(flatten)]
    pub(crate) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(crate) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    patient_id: String,
    slide_id: String,
    roi_id: String,
    batch_id: String,
    cohort_id: String,
    exposure: f64,
    outcome: f64,
}

pub(super) fn run(options: Options) -> Result<(), CliError> {
    let prepared = prepare(&options)?;
    let result = execute(&prepared)?;
    publish_json(
        &options.out,
        &result.into_fit(prepared.request, prepared.input_identity),
    )
}

const WORKER: &str = "marklab_pymc_gaussian_crossed_nested_hierarchy_worker.py";

pub(crate) type PreparedGaussianCrossedNestedHierarchy =
    Prepared<GaussianCrossedNestedHierarchyWorkerRequest, GaussianCrossedNestedInputIdentity>;

pub(crate) fn prepare(
    options: &Options,
) -> Result<PreparedGaussianCrossedNestedHierarchy, CliError> {
    let observations = read_observations(&options.input)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = GaussianCrossedNestedHierarchyWorkerRequest::new(
        GaussianCrossedNestedHierarchySpec {
            intercept_prior_sd: options.intercept_prior_sd,
            slope_prior_sd: options.slope_prior_sd,
            component_prior_sd: options.component_prior_sd,
            observations,
        },
        options.nuts.spec(),
        identity.environment_lock_sha256,
        identity.worker_sha256,
        options.timeout_seconds,
    )?;
    let counts = request.counts();
    let observation_bytes = serde_json::to_vec(&request.observations)?;
    let input_identity = GaussianCrossedNestedInputIdentity {
        path: options.input.display().to_string(),
        patients: counts.patients,
        slides: counts.slides,
        rois: counts.rois,
        batches: counts.batches,
        cohorts: counts.cohorts,
        observations: counts.observations,
        observation_data_sha256: sha256_hex(&observation_bytes),
    };
    Prepared::new(request, input_identity, options.timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedGaussianCrossedNestedHierarchy,
) -> Result<GaussianCrossedNestedWorkerResult, CliError> {
    prepared.execute_worker(WORKER, GaussianCrossedNestedWorkerResult::validate)
}

fn read_observations(
    path: &std::path::Path,
) -> Result<Vec<GaussianCrossedNestedObservation>, CliError> {
    super::read_exact_csv(
        path,
        None,
        &[
            "patient_id",
            "slide_id",
            "roi_id",
            "batch_id",
            "cohort_id",
            "exposure",
            "outcome",
        ],
        "crossed/nested hierarchy CSV headers must be exactly: patient_id,slide_id,roi_id,batch_id,cohort_id,exposure,outcome",
        Some((4_096, "crossed/nested hierarchy input exceeds 4096 observations")),
        |row: ObservationRow| GaussianCrossedNestedObservation {
            patient_id: row.patient_id,
            slide_id: row.slide_id,
            roi_id: row.roi_id,
            batch_id: row.batch_id,
            cohort_id: row.cohort_id,
            exposure: row.exposure,
            outcome: row.outcome,
        },
    )
}
