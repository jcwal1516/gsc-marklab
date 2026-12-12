use marklab_bayes::{
    json_sha256, PoissonExposureObservation, PoissonLaplaceInputIdentity, PoissonLaplaceSpec,
    PoissonLaplaceWorkerRequest, PoissonLaplaceWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::PoissonLogRateLaplaceArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_scipy_pytensor_laplace_worker.py";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    observation_id: String,
    count: u64,
    exposure: f64,
}

pub(super) fn run(args: PoissonLogRateLaplaceArgs) -> Result<(), CliError> {
    let PoissonLogRateLaplaceArgs {
        input: input_path,
        prior_mean,
        prior_sd,
        initial_log_rate,
        max_iterations,
        gradient_tolerance,
        seed,
        timeout_seconds,
        out,
    } = args;
    let observations = read_observations(&input_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = PoissonLaplaceWorkerRequest::new(
        PoissonLaplaceSpec {
            prior_mean,
            prior_sd,
            initial_log_rate,
            max_iterations,
            gradient_tolerance,
            observations,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
        seed,
    )?;
    let identity = PoissonLaplaceInputIdentity {
        path: input_path.display().to_string(),
        observation_count: request.observations.len(),
        observations_sha256: json_sha256(&request.observations)?,
    };
    Prepared::new(request, identity, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        PoissonLaplaceWorkerResult::validate,
        PoissonLaplaceWorkerResult::into_fit,
    )
}

fn read_observations(path: &std::path::Path) -> Result<Vec<PoissonExposureObservation>, CliError> {
    super::read_exact_csv(
        path,
        Some("Poisson Laplace input must be a regular file within the 16 MiB limit"),
        &["observation_id", "count", "exposure"],
        "Poisson Laplace headers must be exactly: observation_id,count,exposure",
        Some((100_000, "Poisson Laplace observation count exceeds 100000")),
        |row: ObservationRow| PoissonExposureObservation {
            observation_id: row.observation_id,
            count: row.count,
            exposure: row.exposure,
        },
    )
}
