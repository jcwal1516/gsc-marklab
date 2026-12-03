use marklab_bayes::{NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest, SbcControls};

use super::cli_schema::BetaBinomialGroupGenderSlideHierarchySbcArgs;
use super::{beta_binomial_group_gender_slide_hierarchy, cross_backend, CliError};

pub(super) fn run(args: BetaBinomialGroupGenderSlideHierarchySbcArgs) -> Result<(), CliError> {
    let BetaBinomialGroupGenderSlideHierarchySbcArgs {
        model,
        replicates,
        minimum_rank_uniformity_p_value,
        minimum_coverage_90,
        maximum_coverage_90,
        out: output_path,
    } = args;
    let prepared = beta_binomial_group_gender_slide_hierarchy::prepare(model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &output_path, |identity| {
        Ok(NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest::new(
            prepared.request,
            SbcControls {
                replicates,
                minimum_rank_uniformity_p_value,
                minimum_coverage: minimum_coverage_90,
                maximum_coverage: maximum_coverage_90,
            },
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
