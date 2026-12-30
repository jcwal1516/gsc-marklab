use std::path::Path;

use marklab_bayes::{
    sha256_hex, NormalMeanInputIdentity, NormalMeanSpec, NormalMeanWorkerRequest, WorkerResult,
};
use serde::Deserialize;

use super::worker_identity;
use super::Prepared;
use super::{cli_schema::NormalMeanArgs, publish_json, CliError};

pub(super) fn run(args: NormalMeanArgs) -> Result<(), CliError> {
    let prepared = prepare_normal_mean(&args)?;
    let worker_result = execute_normal_mean(&prepared)?;
    let fit = worker_result.into_fit(prepared.request, prepared.input_identity);
    publish_json(&args.out, &fit)
}

const WORKER: &str = "marklab_pymc_worker.py";

pub(crate) type PreparedNormalMean = Prepared<NormalMeanWorkerRequest, NormalMeanInputIdentity>;

pub(crate) fn prepare_normal_mean(args: &NormalMeanArgs) -> Result<PreparedNormalMean, CliError> {
    let observations = read_observations(&args.input)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = NormalMeanWorkerRequest::new(
        &NormalMeanSpec {
            prior_mean: args.prior_mean,
            prior_sd: args.prior_sd,
            known_sigma: args.known_sigma,
            observations: observations.clone(),
        },
        args.nuts.spec(),
        identity.environment_lock_sha256,
        identity.worker_sha256,
        args.timeout_seconds,
    )?;
    let input_identity = NormalMeanInputIdentity {
        path: args.input.display().to_string(),
        observation_count: observations.len(),
        observations_sha256: observations_digest(&observations),
    };
    Prepared::new(request, input_identity, args.timeout_seconds)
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
    super::read_exact_csv(
        path,
        None,
        &["observation"],
        "normal-mean CSV headers must be exactly: observation",
        Some((100_000, "observation count exceeds 100000")),
        |row: ObservationRow| row.observation,
    )
}

pub(super) fn observations_digest(observations: &[f64]) -> String {
    let mut canonical = b"marklab-normal-mean-observations-v1\0".to_vec();
    canonical.extend_from_slice(&(observations.len() as u64).to_be_bytes());
    for observation in observations {
        canonical.extend_from_slice(&observation.to_bits().to_be_bytes());
    }
    sha256_hex(&canonical)
}
