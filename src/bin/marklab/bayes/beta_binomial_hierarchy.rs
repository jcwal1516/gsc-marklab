use marklab_bayes::{
    json_sha256, BetaBinomialHierarchyInputIdentity, BetaBinomialHierarchySpec,
    BetaBinomialHierarchyWorkerRequest, BetaBinomialHierarchyWorkerResult, BetaBinomialPatientData,
};
use serde::Deserialize;

use super::cli_schema::{BetaBinomialArgs, Fit};
use super::cross_backend::checked_model_args;
use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatientRow {
    patient_id: String,
    successes: u64,
    trials: u64,
}

pub(super) fn run(args: Fit<BetaBinomialArgs>) -> Result<(), CliError> {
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

const WORKER: &str = "marklab_pymc_beta_binomial_hierarchy_worker.py";

pub(crate) type PreparedBetaBinomialHierarchy =
    Prepared<BetaBinomialHierarchyWorkerRequest, BetaBinomialHierarchyInputIdentity>;

checked_model_args!(
    BetaBinomialArgs,
    BetaBinomialHierarchy,
    PreparedBetaBinomialHierarchy,
    |self| prepare(self),
    {
        "population_alpha" => population_alpha,
        "population_beta" => population_beta,
        "concentration_sd" => concentration_prior_sd,
    }
);

pub(crate) fn prepare(model: BetaBinomialArgs) -> Result<PreparedBetaBinomialHierarchy, CliError> {
    let BetaBinomialArgs {
        input: input_path,
        population_alpha,
        population_beta,
        concentration_prior_sd,
        nuts,
        timeout_seconds,
    } = model;
    let sampling = nuts.spec();
    let input_bytes = super::read_input(&input_path, "beta-binomial patient input exceeds 16 MiB")?;
    let patients = super::labelled_csv_rows(
        &input_bytes,
        "invalid beta-binomial patient CSV",
        |row: PatientRow| BetaBinomialPatientData {
            patient_id: row.patient_id,
            successes: row.successes,
            trials: row.trials,
        },
    )?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = BetaBinomialHierarchyWorkerRequest::new(
        BetaBinomialHierarchySpec {
            population_alpha,
            population_beta,
            concentration_prior_sd,
            patients,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input_identity = BetaBinomialHierarchyInputIdentity {
        path: input_path.display().to_string(),
        patient_data_sha256: json_sha256(&request.patients)?,
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedBetaBinomialHierarchy,
) -> Result<BetaBinomialHierarchyWorkerResult, CliError> {
    prepared.execute_worker(WORKER, BetaBinomialHierarchyWorkerResult::validate)
}
