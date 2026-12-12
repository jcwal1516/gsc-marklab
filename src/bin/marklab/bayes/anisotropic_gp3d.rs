use marklab_bayes::{
    AnisotropicGp3dInputIdentity, AnisotropicGp3dObservation, AnisotropicGp3dPredictionCoordinate,
    AnisotropicGp3dSpec, AnisotropicGp3dWorkerRequest, AnisotropicGp3dWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::AnisotropicGp3dArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_pymc_anisotropic_gp3d_worker.py";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    observation_id: String,
    x_um: f64,
    y_um: f64,
    z_um: f64,
    value: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionRow {
    prediction_id: String,
    x_um: f64,
    y_um: f64,
    z_um: f64,
}

pub(super) fn run(args: AnisotropicGp3dArgs) -> Result<(), CliError> {
    let AnisotropicGp3dArgs {
        input: input_path,
        predict: prediction_path,
        mean_prior_mean,
        mean_prior_sd,
        amplitude_prior_sd,
        length_scale_x_prior_sd_um,
        length_scale_y_prior_sd_um,
        length_scale_z_prior_sd_um,
        noise_prior_sd,
        jitter,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let length_scale_prior_sd_um = [
        length_scale_x_prior_sd_um,
        length_scale_y_prior_sd_um,
        length_scale_z_prior_sd_um,
    ];
    let sampling = nuts.spec();
    let observations = read_observations(&input_path)?;
    let predictions = read_predictions(&prediction_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = AnisotropicGp3dWorkerRequest::new(
        AnisotropicGp3dSpec {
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
    let input = AnisotropicGp3dInputIdentity {
        observation_path: input_path.display().to_string(),
        prediction_path: prediction_path.display().to_string(),
        observations: request.observations.len(),
        predictions: request.predictions.len(),
        data_sha256: super::gp::data_digest(&request.observations, &request.predictions)?,
    };
    Prepared::new(request, input, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        AnisotropicGp3dWorkerResult::validate,
        AnisotropicGp3dWorkerResult::into_fit,
    )
}

fn read_observations(path: &std::path::Path) -> Result<Vec<AnisotropicGp3dObservation>, CliError> {
    super::read_exact_csv(
        path,
        Some(INPUT_FILE_MESSAGE),
        &["observation_id", "x_um", "y_um", "z_um", "value"],
        "anisotropic 3-D GP observation headers must be exactly: observation_id,x_um,y_um,z_um,value",
        Some((64, "anisotropic 3-D GP observation count exceeds 64")),
        |row: ObservationRow| AnisotropicGp3dObservation {
            observation_id: row.observation_id,
            coordinates_um: [row.x_um, row.y_um, row.z_um],
            value: row.value,
        },
    )
}

fn read_predictions(
    path: &std::path::Path,
) -> Result<Vec<AnisotropicGp3dPredictionCoordinate>, CliError> {
    super::read_exact_csv(
        path,
        Some(INPUT_FILE_MESSAGE),
        &["prediction_id", "x_um", "y_um", "z_um"],
        "anisotropic 3-D GP prediction headers must be exactly: prediction_id,x_um,y_um,z_um",
        Some((512, "anisotropic 3-D GP prediction count exceeds 512")),
        |row: PredictionRow| AnisotropicGp3dPredictionCoordinate {
            prediction_id: row.prediction_id,
            coordinates_um: [row.x_um, row.y_um, row.z_um],
        },
    )
}

const INPUT_FILE_MESSAGE: &str =
    "anisotropic 3-D GP input must be a regular file within the 16 MiB limit";
