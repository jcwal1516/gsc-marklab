use marklab_bayes::{
    json_sha256, ExactGpInputIdentity, ExactGpSpec, ExactGpWorkerRequest, ExactGpWorkerResult,
    GpObservation, GpPredictionCoordinate,
};
use serde::{Deserialize, Serialize};

use super::cli_schema::GpRegressionArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_pymc_gp_worker.py";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    observation_id: String,
    x_um: f64,
    value: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionRow {
    prediction_id: String,
    x_um: f64,
}

pub(super) fn run(args: GpRegressionArgs) -> Result<(), CliError> {
    let GpRegressionArgs {
        input: input_path,
        predict: prediction_path,
        mean_prior_mean,
        mean_prior_sd,
        amplitude_prior_sd,
        length_scale_prior_sd_um,
        noise_prior_sd,
        jitter,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let observations = read_observations(
        &input_path,
        INPUT_FILE_MESSAGE,
        "GP observation headers must be exactly: observation_id,x_um,value",
        (128, "exact GP observation count exceeds 128"),
    )?;
    let predictions = read_predictions(
        &prediction_path,
        INPUT_FILE_MESSAGE,
        "GP prediction headers must be exactly: prediction_id,x_um",
        (2_048, "exact GP prediction count exceeds 2048"),
    )?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = ExactGpWorkerRequest::new(
        ExactGpSpec {
            mean_prior_mean,
            mean_prior_sd,
            amplitude_prior_sd,
            length_scale_prior_sd_um,
            noise_prior_sd,
            jitter,
            observations,
            predictions,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input = ExactGpInputIdentity {
        observation_path: input_path.display().to_string(),
        prediction_path: prediction_path.display().to_string(),
        observations: request.observations.len(),
        predictions: request.predictions.len(),
        data_sha256: data_digest(&request.observations, &request.predictions)?,
    };
    Prepared::new(request, input, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        ExactGpWorkerResult::validate,
        ExactGpWorkerResult::into_fit,
    )
}

pub(super) fn read_observations(
    path: &std::path::Path,
    file_error: &str,
    header_error: &str,
    limit: (usize, &str),
) -> Result<Vec<GpObservation>, CliError> {
    super::read_exact_csv(
        path,
        Some(file_error),
        &["observation_id", "x_um", "value"],
        header_error,
        Some(limit),
        |row: ObservationRow| GpObservation {
            observation_id: row.observation_id,
            x_um: row.x_um,
            value: row.value,
        },
    )
}

pub(super) fn read_predictions(
    path: &std::path::Path,
    file_error: &str,
    header_error: &str,
    limit: (usize, &str),
) -> Result<Vec<GpPredictionCoordinate>, CliError> {
    super::read_exact_csv(
        path,
        Some(file_error),
        &["prediction_id", "x_um"],
        header_error,
        Some(limit),
        |row: PredictionRow| GpPredictionCoordinate {
            prediction_id: row.prediction_id,
            x_um: row.x_um,
        },
    )
}

const INPUT_FILE_MESSAGE: &str = "GP input must be a regular file within the 16 MiB limit";

pub(super) fn data_digest<O: Serialize, P: Serialize>(
    observations: &[O],
    predictions: &[P],
) -> Result<String, marklab_bayes::BayesError> {
    json_sha256(&serde_json::json!({
        "observations": observations,
        "predictions": predictions,
    }))
}
