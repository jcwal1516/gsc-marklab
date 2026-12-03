use std::{
    fs,
    path::{Path, PathBuf},
};

use marklab_bayes::{
    sha256_hex, NormalMeanInputIdentity, NormalMeanSpec, NormalMeanWorkerRequest, NutsSamplingSpec,
    WorkerResult,
};
use serde::Deserialize;

use super::worker_identity;
use super::Prepared;
use super::{cli_schema::NormalMeanArgs, publish_json, CliError};

const MAXIMUM_INPUT_BYTES: u64 = 16 * 1024 * 1024;

pub(super) fn run(args: NormalMeanArgs) -> Result<(), CliError> {
    let NormalMeanArgs {
        input: input_path,
        prior_mean,
        prior_sd,
        known_sigma,
        nuts,
        timeout_seconds,
        out: output_path,
    } = args;
    let sampling = nuts.spec();
    let prepared = prepare_normal_mean(
        input_path,
        prior_mean,
        prior_sd,
        known_sigma,
        sampling,
        timeout_seconds,
    )?;
    let worker_result = execute_normal_mean(&prepared)?;
    let fit = worker_result.into_fit(prepared.request, prepared.input_identity);
    publish_json(&output_path, &fit)
}

const WORKER: &str = "marklab_pymc_worker.py";

pub(crate) type PreparedNormalMean = Prepared<NormalMeanWorkerRequest, NormalMeanInputIdentity>;

pub(crate) fn prepare_normal_mean(
    input_path: PathBuf,
    prior_mean: f64,
    prior_sd: f64,
    known_sigma: f64,
    sampling: NutsSamplingSpec,
    timeout_seconds: u64,
) -> Result<PreparedNormalMean, CliError> {
    let observations = read_observations(&input_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = NormalMeanWorkerRequest::new(
        &NormalMeanSpec {
            prior_mean,
            prior_sd,
            known_sigma,
            observations: observations.clone(),
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input_identity = NormalMeanInputIdentity {
        path: input_path.display().to_string(),
        observation_count: observations.len(),
        observations_sha256: observations_digest(&observations),
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(crate) fn execute_normal_mean(prepared: &PreparedNormalMean) -> Result<WorkerResult, CliError> {
    prepared.execute_worker(WORKER, WorkerResult::validate)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    observation: f64,
}

pub(super) fn read_observations(path: &Path) -> Result<Vec<f64>, CliError> {
    let metadata = fs::metadata(path).map_err(|source| CliError::Io {
        path: path.to_owned(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(CliError::Input(format!(
            "input must be a regular file: {}",
            path.display()
        )));
    }
    if metadata.len() > MAXIMUM_INPUT_BYTES {
        return Err(CliError::Input(format!(
            "input exceeds the {MAXIMUM_INPUT_BYTES}-byte limit"
        )));
    }
    let mut reader = csv::ReaderBuilder::new().from_path(path)?;
    if !reader.headers()?.iter().eq(["observation"]) {
        return Err(CliError::Input(
            "normal-mean CSV headers must be exactly: observation".into(),
        ));
    }
    let mut observations = Vec::new();
    for row in reader.deserialize::<ObservationRow>() {
        observations.push(row?.observation);
        if observations.len() > 100_000 {
            return Err(CliError::Input("observation count exceeds 100000".into()));
        }
    }
    Ok(observations)
}

pub(super) fn observations_digest(observations: &[f64]) -> String {
    let mut canonical = b"marklab-normal-mean-observations-v1\0".to_vec();
    canonical.extend_from_slice(&(observations.len() as u64).to_be_bytes());
    for observation in observations {
        canonical.extend_from_slice(&observation.to_bits().to_be_bytes());
    }
    sha256_hex(&canonical)
}
