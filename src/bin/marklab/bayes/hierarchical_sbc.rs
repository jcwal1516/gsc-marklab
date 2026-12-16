use marklab_bayes::NumpyroHierarchySbcWorkerRequest;

use super::cli_schema::{NormalSimulation, Sbc};
use super::{cross_backend, CliError};

pub(super) fn run(args: Sbc<NormalSimulation>) -> Result<(), CliError> {
    let NormalSimulation {
        model,
        patients,
        observations_per_patient,
    } = args.model;
    let timeout_seconds = model.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroHierarchySbcWorkerRequest::new(
            model.global_prior_mean,
            model.global_prior_sd,
            model.between_patient_sd_prior,
            model.known_sigma,
            patients,
            observations_per_patient,
            args.replicates,
            model.nuts.spec(),
            args.minimum_rank_uniformity_p_value,
            args.minimum_coverage_90,
            args.maximum_coverage_90,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
