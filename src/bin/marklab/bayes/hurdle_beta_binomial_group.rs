use marklab_bayes::{
    json_sha256, HurdleBetaBinomialGroupInputIdentity, HurdleBetaBinomialGroupPatientData,
    HurdleBetaBinomialGroupSpec, HurdleBetaBinomialGroupWorkerRequest,
    HurdleBetaBinomialGroupWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::{Fit, GroupContrast, HurdleBetaBinomialArgs};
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

pub(super) fn run(args: Fit<HurdleBetaBinomialArgs>) -> Result<(), CliError> {
    let prepared = prepare(args.model)?;
    let result = execute(&prepared)?;
    publish_json(
        &args.out,
        &result.into_result(prepared.request, prepared.input_identity),
    )
}

const WORKER: &str = "marklab_pymc_hurdle_beta_binomial_group_worker.py";

pub(crate) type PreparedHurdleBetaBinomialGroup =
    Prepared<HurdleBetaBinomialGroupWorkerRequest, HurdleBetaBinomialGroupInputIdentity>;

pub(crate) fn prepare(
    model: HurdleBetaBinomialArgs,
) -> Result<PreparedHurdleBetaBinomialGroup, CliError> {
    let HurdleBetaBinomialArgs {
        input: input_path,
        groups: GroupContrast {
            reference_group,
            comparison_group,
        },
        presence_intercept_prior_mean,
        presence_intercept_prior_sd,
        presence_group_effect_prior_sd,
        abundance_intercept_prior_mean,
        abundance_intercept_prior_sd,
        abundance_group_effect_prior_sd,
        concentration_prior_sd,
        timeout_seconds,
        nuts,
    } = model;
    let sampling = nuts.spec();

    let input_bytes = super::read_input(&input_path, "hurdle beta-binomial input exceeds 16 MiB")?;
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(input_bytes.as_slice());
    let patients = reader
        .deserialize::<PatientRow>()
        .map(|row| {
            row.map(|row| HurdleBetaBinomialGroupPatientData {
                patient_id: row.patient_id,
                group: row.group,
                successes: row.successes,
                trials: row.trials,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = HurdleBetaBinomialGroupWorkerRequest::new(
        HurdleBetaBinomialGroupSpec {
            reference_group: reference_group.clone(),
            comparison_group: comparison_group.clone(),
            presence_intercept_prior_mean,
            presence_intercept_prior_sd,
            presence_group_effect_prior_sd,
            abundance_intercept_prior_mean,
            abundance_intercept_prior_sd,
            abundance_group_effect_prior_sd,
            concentration_prior_sd,
            patients,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input_identity = HurdleBetaBinomialGroupInputIdentity {
        path: input_path.display().to_string(),
        patient_data_sha256: json_sha256(&request.patients)?,
        patient_count: request.patients.len(),
        zero_count: request
            .patients
            .iter()
            .filter(|patient| patient.successes == 0)
            .count(),
        positive_count: request
            .patients
            .iter()
            .filter(|patient| patient.successes > 0)
            .count(),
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
        total_trials: request.patients.iter().map(|patient| patient.trials).sum(),
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedHurdleBetaBinomialGroup,
) -> Result<HurdleBetaBinomialGroupWorkerResult, CliError> {
    prepared.execute_worker(WORKER, HurdleBetaBinomialGroupWorkerResult::validate)
}
