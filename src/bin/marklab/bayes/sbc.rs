use marklab_bayes::{NormalMeanSbcSpec, NormalMeanSbcWorkerRequest, NormalMeanSbcWorkerResult};

use super::cli_schema::NormalMeanSbcArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_numpy_scipy_sbc_worker.py";

pub(super) fn run(args: NormalMeanSbcArgs) -> Result<(), CliError> {
    let NormalMeanSbcArgs {
        prior_mean,
        prior_sd,
        known_sigma,
        observations_per_replicate,
        replicates,
        posterior_draws,
        seed,
        timeout_seconds,
        out,
    } = args;
    let output_path = out;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = NormalMeanSbcWorkerRequest::new(
        NormalMeanSbcSpec {
            prior_mean,
            prior_sd,
            known_sigma,
            observations_per_replicate,
            replicates,
            posterior_draws,
            seed,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    Prepared::new(request, (), timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &output_path,
        NormalMeanSbcWorkerResult::validate,
        |result, request, ()| result.into_result(request),
    )
}
