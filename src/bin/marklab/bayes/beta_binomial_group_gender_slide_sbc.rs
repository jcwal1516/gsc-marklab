use marklab_bayes::NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest;

use super::cli_schema::{BetaBinomialSlideArgs, Sbc};
use super::{beta_binomial_group_gender_slide_hierarchy, cross_backend, CliError};

pub(super) fn run(args: Sbc<BetaBinomialSlideArgs>) -> Result<(), CliError> {
    let controls = args.controls();
    let prepared = beta_binomial_group_gender_slide_hierarchy::prepare(args.model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest::new(
            prepared.request,
            controls,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
