use marklab_bayes::{
    sha256_hex, PredictionCalibrationMetrics, PredictionCalibrationRow, PredictionCalibrationSpec,
    PredictionCalibrationWorkerRequest, PredictionCalibrationWorkerResult,
};
use serde::{Deserialize, Serialize};

use super::cli_schema::{CalibratePredictionsArgs, CalibrationMethod};
use super::worker_identity;
use super::{embedding_spatial, publish_json, run_worker, CliError};

#[derive(Debug, Deserialize)]
struct InputRow {
    patient_id: String,
    split: String,
    score: f64,
    label: u8,
}

pub(super) fn run(args: CalibratePredictionsArgs) -> Result<(), CliError> {
    let CalibratePredictionsArgs {
        input,
        method: CalibrationMethod::PlattLogistic,
        bins,
        timeout_seconds,
        out,
    } = args;
    let input_bytes = embedding_spatial::read(&input)?;
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(input_bytes.as_slice());
    if !reader
        .headers()?
        .iter()
        .eq(["patient_id", "split", "score", "label"])
    {
        return Err(CliError::Input("calibration CSV header differs".into()));
    }
    let rows = reader
        .deserialize::<InputRow>()
        .map(|row| {
            let row = row?;
            Ok(PredictionCalibrationRow {
                patient_id: row.patient_id,
                split: row.split,
                score: row.score,
                label: row.label,
            })
        })
        .collect::<Result<Vec<_>, csv::Error>>()?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker_name = "marklab_scipy_prediction_calibration_worker.py";
    let identity = worker_identity(repository, worker_name)?;
    let request = PredictionCalibrationWorkerRequest::new(
        PredictionCalibrationSpec {
            rows,
            bins,
            timeout_seconds,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
    )?;
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = sha256_hex(&request_bytes);
    let result_bytes = run_worker(repository, worker_name, &request_bytes, timeout_seconds)?;
    let result: PredictionCalibrationWorkerResult = serde_json::from_slice(&result_bytes)?;
    result.validate(&request, &request_sha256)?;
    publish_json(
        &out,
        &Output {
            format: "marklab.prediction_calibration",
            version: 1,
            backend: result.backend,
            input_sha256: sha256_hex(&input_bytes),
            request_sha256: result.request_sha256,
            method: "platt_logistic",
            fit_split: "training_oof",
            evaluation_split: "test",
            calibrator: result.calibrator,
            predictions: result.predictions,
            metrics: result.metrics,
        },
    )
}

#[derive(Serialize)]
struct Output {
    format: &'static str,
    version: u32,
    backend: marklab_bayes::WorkerBackend,
    input_sha256: String,
    request_sha256: String,
    method: &'static str,
    fit_split: &'static str,
    evaluation_split: &'static str,
    calibrator: marklab_bayes::PlattCalibrator,
    predictions: Vec<marklab_bayes::CalibratedPrediction>,
    metrics: PredictionCalibrationMetrics,
}
