use std::fs;

use marklab_bayes::{
    json_sha256, BetaBinomialHierarchyInputIdentity, BetaBinomialHierarchySpec,
    BetaBinomialHierarchyWorkerRequest, BetaBinomialHierarchyWorkerResult, BetaBinomialPatientData,
};
use serde::Deserialize;

use super::cli_schema::{BetaBinomialHierarchyArgs, BetaBinomialHierarchyModelArgs};
use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError, MAXIMUM_INPUT_BYTES};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatientRow {
    patient_id: String,
    successes: u64,
    trials: u64,
}

pub(super) fn run(args: BetaBinomialHierarchyArgs) -> Result<(), CliError> {
    let BetaBinomialHierarchyArgs { model, out } = args;
    let output_path = out;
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

pub(crate) fn prepare(
    model: BetaBinomialHierarchyModelArgs,
) -> Result<PreparedBetaBinomialHierarchy, CliError> {
    let BetaBinomialHierarchyModelArgs {
        input: input_path,
        population_alpha,
        population_beta,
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
            "beta-binomial patient input exceeds 16 MiB".into(),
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
            row.map(|row| BetaBinomialPatientData {
                patient_id: row.patient_id,
                successes: row.successes,
                trials: row.trials,
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| CliError::Input(format!("invalid beta-binomial patient CSV: {error}")))?;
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
