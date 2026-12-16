use marklab_bayes::NumpyroGriddedLgcpSbcWorkerRequest;

use super::cli_schema::{GriddedLgcpModelArgs, Sbc};
use super::{cross_backend, gridded_lgcp_fit, CliError};

pub(super) fn run(args: Sbc<GriddedLgcpModelArgs>) -> Result<(), CliError> {
    let prepared = gridded_lgcp_fit::prepare(None, args.model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroGriddedLgcpSbcWorkerRequest::new(
            prepared.request,
            args.replicates,
            args.minimum_rank_uniformity_p_value,
            args.minimum_coverage_90,
            args.maximum_coverage_90,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
