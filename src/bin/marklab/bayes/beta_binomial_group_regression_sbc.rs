use marklab_bayes::NumpyroBetaBinomialGroupSbcWorkerRequest;

use super::cli_schema::{BetaBinomialGroupArgs, Sbc};
use super::{beta_binomial_group_regression, cross_backend, CliError};

pub(super) fn run(args: Sbc<BetaBinomialGroupArgs>) -> Result<(), CliError> {
    let controls = args.controls();
    let prepared = beta_binomial_group_regression::prepare(args.model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroBetaBinomialGroupSbcWorkerRequest::new(
            prepared.request,
            controls,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
