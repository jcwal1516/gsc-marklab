use marklab_bayes::{
    json_sha256, BetaBinomialGroupPatientData, BetaBinomialGroupRegressionInputIdentity,
    BetaBinomialGroupRegressionSpec, BetaBinomialGroupRegressionWorkerRequest,
    BetaBinomialGroupRegressionWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::{BetaBinomialGroupArgs, Fit, GroupContrast};
use super::cross_backend::checked_model_args;
use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatientRow {
    patient_id: String,
    group: String,
    successes: u64,
    trials: u64,
}

pub(super) fn run(args: Fit<BetaBinomialGroupArgs>) -> Result<(), CliError> {
    let Fit {
        model,
        out: output_path,
    } = args;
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

checked_model_args!(
    BetaBinomialGroupArgs,
    BetaBinomialGroupRegression,
    PreparedBetaBinomialGroupRegression,
    |self| prepare(self),
    {
        "intercept_sd" => intercept_prior_sd,
        "group_effect_sd" => group_effect_prior_sd,
        "concentration_sd" => concentration_prior_sd,
    }
);

pub(crate) fn prepare(
    model: BetaBinomialGroupArgs,
) -> Result<PreparedBetaBinomialGroupRegression, CliError> {
    let BetaBinomialGroupArgs {
        input: input_path,
        groups: GroupContrast {
            reference_group,
            comparison_group,
        },
        intercept_prior_mean,
        intercept_prior_sd,
        group_effect_prior_sd,
        concentration_prior_sd,
        nuts,
        timeout_seconds,
    } = model;
    let sampling = nuts.spec();
    let input_bytes = super::read_input(&input_path, "beta-binomial group input exceeds 16 MiB")?;
    let patients = super::labelled_csv_rows(
        &input_bytes,
        "invalid beta-binomial group patient CSV",
        |row: PatientRow| BetaBinomialGroupPatientData {
            patient_id: row.patient_id,
            group: row.group,
            successes: row.successes,
            trials: row.trials,
        },
    )?;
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
