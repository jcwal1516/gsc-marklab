use marklab_bayes::NumpyroDirichletMultinomialGroupSbcWorkerRequest;

use super::cli_schema::{DirichletGroupArgs, Sbc};
use super::{cross_backend, dirichlet_multinomial_group, CliError};

pub(super) fn run(args: Sbc<DirichletGroupArgs>) -> Result<(), CliError> {
    let controls = args.controls();
    let prepared = dirichlet_multinomial_group::prepare(args.model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroDirichletMultinomialGroupSbcWorkerRequest::new(
            prepared.request,
            controls,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
