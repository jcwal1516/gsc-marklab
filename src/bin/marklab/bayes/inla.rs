use marklab_bayes::{
    json_sha256, PoissonExposureObservation, PoissonInlaInputIdentity, PoissonInlaSpec,
    PoissonInlaWorkerRequest, PoissonInlaWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::PoissonLognormalInlaArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_scipy_pytensor_pymc_inla_worker.py";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    region_id: String,
    count: u64,
    exposure: f64,
}

pub(super) fn run(args: PoissonLognormalInlaArgs) -> Result<(), CliError> {
    let PoissonLognormalInlaArgs {
        input: input_path,
        latent_mean,
        tau_shape,
        tau_rate,
        log_tau_min,
        log_tau_max,
        grid_points,
        endpoint_mass_limit,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let observations = read_observations(&input_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = PoissonInlaWorkerRequest::new(
        PoissonInlaSpec {
            latent_mean,
            tau_shape,
            tau_rate,
            log_tau_min,
            log_tau_max,
            grid_points,
            endpoint_mass_limit,
            observations,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let identity = PoissonInlaInputIdentity {
        path: input_path.display().to_string(),
        region_count: request.observations.len(),
        observations_sha256: json_sha256(&request.observations)?,
    };
    Prepared::new(request, identity, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        PoissonInlaWorkerResult::validate,
        PoissonInlaWorkerResult::into_fit,
    )
}

fn read_observations(path: &std::path::Path) -> Result<Vec<PoissonExposureObservation>, CliError> {
    super::read_exact_csv(
        path,
        Some("Poisson INLA input must be a regular file within the 16 MiB limit"),
        &["region_id", "count", "exposure"],
        "Poisson INLA headers must be exactly: region_id,count,exposure",
        Some((16, "Poisson INLA region count exceeds 16")),
        |row: ObservationRow| PoissonExposureObservation {
            observation_id: row.region_id,
            count: row.count,
            exposure: row.exposure,
        },
    )
}
