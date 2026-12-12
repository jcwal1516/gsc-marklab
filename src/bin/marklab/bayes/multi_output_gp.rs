use marklab_bayes::{
    MultiOutputGpInputIdentity, MultiOutputGpObservation, MultiOutputGpSpec,
    MultiOutputGpWorkerRequest, MultiOutputGpWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::MultiOutputGpArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_pymc_multi_output_gp_worker.py";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    coordinate_id: String,
    x_um: f64,
    output_a: f64,
    output_b: f64,
}

pub(super) fn run(args: MultiOutputGpArgs) -> Result<(), CliError> {
    let MultiOutputGpArgs {
        input: input_path,
        predict: prediction_path,
        output_a_name,
        output_b_name,
        mean_prior_sd,
        amplitude_prior_sd,
        length_scale_prior_sd_um,
        loading_b_prior_sd,
        noise_a_sd,
        noise_b_sd,
        jitter,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let observations = read_observations(&input_path)?;
    let predictions = super::gp::read_predictions(
        &prediction_path,
        INPUT_FILE_MESSAGE,
        "multi-output GP prediction headers must be exactly: prediction_id,x_um",
        (1_024, "multi-output GP prediction count exceeds 1024"),
    )?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = MultiOutputGpWorkerRequest::new(
        MultiOutputGpSpec {
            output_a_name,
            output_b_name,
            mean_prior_sd,
            amplitude_prior_sd,
            length_scale_prior_sd_um,
            loading_b_prior_sd,
            noise_a_sd,
            noise_b_sd,
            jitter,
            observations,
            predictions,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input = MultiOutputGpInputIdentity {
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
        MultiOutputGpWorkerResult::validate,
        MultiOutputGpWorkerResult::into_fit,
    )
}

fn read_observations(path: &std::path::Path) -> Result<Vec<MultiOutputGpObservation>, CliError> {
    super::read_exact_csv(
        path,
        Some(INPUT_FILE_MESSAGE),
        &["coordinate_id", "x_um", "output_a", "output_b"],
        "multi-output GP headers must be exactly: coordinate_id,x_um,output_a,output_b",
        Some((64, "multi-output GP observation count exceeds 64")),
        |row: ObservationRow| MultiOutputGpObservation {
            coordinate_id: row.coordinate_id,
            x_um: row.x_um,
            output_a: row.output_a,
            output_b: row.output_b,
        },
    )
}

const INPUT_FILE_MESSAGE: &str =
    "multi-output GP input must be a regular file within the 16 MiB limit";
