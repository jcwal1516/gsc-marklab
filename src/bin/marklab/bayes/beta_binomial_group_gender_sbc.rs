use marklab_bayes::NumpyroBetaBinomialGroupGenderSbcWorkerRequest;

use super::cli_schema::{BetaBinomialGenderArgs, Sbc};
use super::{beta_binomial_group_gender_regression, cross_backend, CliError};

pub(super) fn run(args: Sbc<BetaBinomialGenderArgs>) -> Result<(), CliError> {
    let controls = args.controls();
    let prepared = beta_binomial_group_gender_regression::prepare(args.model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroBetaBinomialGroupGenderSbcWorkerRequest::new(
            prepared.request,
            controls,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
