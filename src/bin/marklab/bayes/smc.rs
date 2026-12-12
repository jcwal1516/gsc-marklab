use marklab_bayes::{
    NormalMeanSmcInputIdentity, NormalMeanSmcWorkerRequest, NormalMeanSmcWorkerResult,
    NormalMeanSpec, SmcSamplingSpec,
};

use super::cli_schema::NormalMeanSmcArgs;
use super::worker_identity;
use super::{observations_digest, read_observations, CliError, Prepared};

const WORKER: &str = "marklab_pymc_smc_worker.py";

pub(super) fn run(args: NormalMeanSmcArgs) -> Result<(), CliError> {
    let NormalMeanSmcArgs {
        input: input_path,
        prior_mean,
        prior_sd,
        known_sigma,
        particles,
        chains,
        ess_target,
        correlation_threshold,
        seed,
        timeout_seconds,
        out,
    } = args;
    let sampling = SmcSamplingSpec {
        particles,
        chains,
        ess_target,
        correlation_threshold,
        seed,
    };
    let observations = read_observations(&input_path)?;
    let input = NormalMeanSmcInputIdentity {
        path: input_path.display().to_string(),
        observation_count: observations.len(),
        observations_sha256: observations_digest(&observations),
    };
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = NormalMeanSmcWorkerRequest::new(
        NormalMeanSpec {
            prior_mean,
            prior_sd,
            known_sigma,
            observations,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    Prepared::new(request, input, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        NormalMeanSmcWorkerResult::validate,
        NormalMeanSmcWorkerResult::into_fit,
    )
}
