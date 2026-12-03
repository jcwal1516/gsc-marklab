use std::fs;

use marklab_bayes::{
    json_sha256, BetaBinomialGroupPatientData, BetaBinomialGroupRegressionInputIdentity,
    BetaBinomialGroupRegressionSpec, BetaBinomialGroupRegressionWorkerRequest,
    BetaBinomialGroupRegressionWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::{BetaBinomialGroupRegressionArgs, BetaBinomialGroupRegressionModelArgs};
use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError, MAXIMUM_INPUT_BYTES};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatientRow {
    patient_id: String,
    group: String,
    successes: u64,
    trials: u64,
}

pub(super) fn run(args: BetaBinomialGroupRegressionArgs) -> Result<(), CliError> {
    let BetaBinomialGroupRegressionArgs { model, out } = args;
    let output_path = out;
    let prepared = prepare(model)?;
    let result = execute(&prepared)?;
    publish_json(
        &output_path,
        &result.into_result(prepared.request, prepared.input_identity),
    )
}

const WORKER: &str = "marklab_pymc_beta_binomial_group_regression_worker.py";

pub(crate) type PreparedBetaBinomialGroupRegression =
    Prepared<BetaBinomialGroupRegressionWorkerRequest, BetaBinomialGroupRegressionInputIdentity>;

pub(crate) fn prepare(
    model: BetaBinomialGroupRegressionModelArgs,
) -> Result<PreparedBetaBinomialGroupRegression, CliError> {
    let BetaBinomialGroupRegressionModelArgs {
        input: input_path,
        reference_group,
        comparison_group,
        intercept_prior_mean,
        intercept_prior_sd,
        group_effect_prior_sd,
        concentration_prior_sd,
        nuts,
        timeout_seconds,
    } = model;
    let sampling = nuts.spec();
    let metadata = fs::metadata(&input_path).map_err(|source| CliError::Io {
        path: input_path.clone(),
        source,
    })?;
    if metadata.len() > MAXIMUM_INPUT_BYTES {
        return Err(CliError::Input(
            "beta-binomial group input exceeds 16 MiB".into(),
        ));
    }
    let input_bytes = fs::read(&input_path).map_err(|source| CliError::Io {
        path: input_path.clone(),
        source,
    })?;
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(input_bytes.as_slice());
    let patients = reader
        .deserialize::<PatientRow>()
        .map(|row| {
            row.map(|row| BetaBinomialGroupPatientData {
                patient_id: row.patient_id,
                group: row.group,
                successes: row.successes,
                trials: row.trials,
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| {
            CliError::Input(format!("invalid beta-binomial group patient CSV: {error}"))
        })?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = BetaBinomialGroupRegressionWorkerRequest::new(
        BetaBinomialGroupRegressionSpec {
            reference_group: reference_group.clone(),
            comparison_group: comparison_group.clone(),
            intercept_prior_mean,
            intercept_prior_sd,
            group_effect_prior_sd,
            concentration_prior_sd,
            patients,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input_identity = BetaBinomialGroupRegressionInputIdentity {
        path: input_path.display().to_string(),
        patient_data_sha256: json_sha256(&request.patients)?,
        reference_patients: request
            .patients
            .iter()
            .filter(|patient| patient.group == reference_group)
            .count(),
        comparison_patients: request
            .patients
            .iter()
            .filter(|patient| patient.group == comparison_group)
            .count(),
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedBetaBinomialGroupRegression,
) -> Result<BetaBinomialGroupRegressionWorkerResult, CliError> {
    prepared.execute_worker(WORKER, BetaBinomialGroupRegressionWorkerResult::validate)
}
