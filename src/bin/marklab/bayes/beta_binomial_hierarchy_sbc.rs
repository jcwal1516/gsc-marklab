use marklab_bayes::NumpyroBetaBinomialSbcWorkerRequest;

use super::cli_schema::{BetaBinomialArgs, Sbc};
use super::{beta_binomial_hierarchy, cross_backend, CliError};

pub(super) fn run(args: Sbc<BetaBinomialArgs>) -> Result<(), CliError> {
    let controls = args.controls();
    let prepared = beta_binomial_hierarchy::prepare(args.model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroBetaBinomialSbcWorkerRequest::new(
            prepared.request,
            controls,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
