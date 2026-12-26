use std::collections::BTreeMap;

use marklab_bayes::{
    json_sha256, BetaBinomialGroupGenderPatientData,
    BetaBinomialGroupGenderRegressionInputIdentity, BetaBinomialGroupGenderRegressionSpec,
    BetaBinomialGroupGenderRegressionWorkerRequest, BetaBinomialGroupGenderRegressionWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::{BetaBinomialGenderArgs, Fit, GroupContrast};
use super::cross_backend::checked_model_args;
use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatientRow {
    patient_id: String,
    group: String,
    gender: String,
    successes: u64,
    trials: u64,
}

pub(super) fn run(args: Fit<BetaBinomialGenderArgs>) -> Result<(), CliError> {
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

const WORKER: &str = "marklab_pymc_beta_binomial_group_gender_regression_worker.py";

pub(crate) type PreparedBetaBinomialGroupGenderRegression = Prepared<
    BetaBinomialGroupGenderRegressionWorkerRequest,
    BetaBinomialGroupGenderRegressionInputIdentity,
>;

checked_model_args!(
    BetaBinomialGenderArgs,
    BetaBinomialGroupGender,
    PreparedBetaBinomialGroupGenderRegression,
    |self| prepare(self),
    {
        "intercept_sd" => intercept_prior_sd,
        "group_effect_sd" => group_effect_prior_sd,
        "gender_effect_sd" => gender_effect_prior_sd,
        "concentration_sd" => concentration_prior_sd,
    }
);

pub(crate) fn prepare(
    model: BetaBinomialGenderArgs,
) -> Result<PreparedBetaBinomialGroupGenderRegression, CliError> {
    let BetaBinomialGenderArgs {
        input: input_path,
        groups: GroupContrast {
            reference_group,
            comparison_group,
        },
        reference_gender,
        comparison_gender,
        intercept_prior_mean,
        intercept_prior_sd,
        group_effect_prior_sd,
        gender_effect_prior_sd,
        concentration_prior_sd,
        nuts,
        timeout_seconds,
    } = model;
    let sampling = nuts.spec();
    let input_bytes = super::read_input(
        &input_path,
        "beta-binomial group/gender input exceeds 16 MiB",
    )?;
    let patients = super::labelled_csv_rows(
        &input_bytes,
        "invalid beta-binomial group/gender patient CSV",
        |row: PatientRow| BetaBinomialGroupGenderPatientData {
            patient_id: row.patient_id,
            group: row.group,
            gender: row.gender,
            successes: row.successes,
            trials: row.trials,
        },
    )?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = BetaBinomialGroupGenderRegressionWorkerRequest::new(
        BetaBinomialGroupGenderRegressionSpec {
            reference_group,
            comparison_group,
            reference_gender,
            comparison_gender,
            intercept_prior_mean,
            intercept_prior_sd,
            group_effect_prior_sd,
            gender_effect_prior_sd,
            concentration_prior_sd,
            patients,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let mut design_cell_counts = BTreeMap::new();
    for patient in &request.patients {
        *design_cell_counts
            .entry(format!("{}:{}", patient.group, patient.gender))
            .or_insert(0) += 1;
    }
    let input_identity = BetaBinomialGroupGenderRegressionInputIdentity {
        path: input_path.display().to_string(),
        patient_data_sha256: json_sha256(&request.patients)?,
        design_cell_counts,
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedBetaBinomialGroupGenderRegression,
) -> Result<BetaBinomialGroupGenderRegressionWorkerResult, CliError> {
    prepared.execute_worker(
        WORKER,
        BetaBinomialGroupGenderRegressionWorkerResult::validate,
    )
}
