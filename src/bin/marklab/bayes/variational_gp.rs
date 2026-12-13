use marklab_bayes::{
    VariationalGpInputIdentity, VariationalGpSpec, VariationalGpWorkerRequest,
    VariationalGpWorkerResult,
};

use super::cli_schema::VariationalGpArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_pymc_variational_gp_worker.py";

pub(super) fn run(args: VariationalGpArgs) -> Result<(), CliError> {
    let VariationalGpArgs {
        input: observation_path,
        predict: prediction_path,
        mean_prior_mean,
        mean_prior_sd,
        amplitude_prior_sd,
        length_scale_prior_sd_um,
        noise_prior_sd,
        jitter,
        inducing_points,
        starts,
        iterations,
        learning_rate,
        posterior_draws,
        seed,
        timeout_seconds,
        out,
    } = args;
    let observations = super::gp::read_observations(
        &observation_path,
        INPUT_FILE_MESSAGE,
        "variational GP headers must be exactly: observation_id,x_um,value",
        (2_000, "variational GP observation count exceeds 2000"),
    )?;
    let predictions = super::gp::read_predictions(
        &prediction_path,
        INPUT_FILE_MESSAGE,
        "variational GP prediction headers must be exactly: prediction_id,x_um",
        (2_048, "variational GP prediction count exceeds 2048"),
    )?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = VariationalGpWorkerRequest::new(
        VariationalGpSpec {
            mean_prior_mean,
            mean_prior_sd,
            amplitude_prior_sd,
            length_scale_prior_sd_um,
            noise_prior_sd,
            jitter,
            inducing_points,
            starts,
            iterations,
            learning_rate,
            posterior_draws,
            seed,
            observations,
            predictions,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input = VariationalGpInputIdentity {
        observation_path: observation_path.display().to_string(),
        prediction_path: prediction_path.display().to_string(),
        observations: request.observations.len(),
        predictions: request.predictions.len(),
        data_sha256: super::gp::data_digest(&request.observations, &request.predictions)?,
    };
    Prepared::new(request, input, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        VariationalGpWorkerResult::validate,
        VariationalGpWorkerResult::into_fit,
    )
}

const INPUT_FILE_MESSAGE: &str =
    "variational GP input must be a regular file within the 16 MiB limit";
