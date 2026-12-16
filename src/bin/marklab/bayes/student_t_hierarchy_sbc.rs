use marklab_bayes::NumpyroStudentTSbcWorkerRequest;

use super::cli_schema::{Sbc, StudentTArgs};
use super::{cross_backend, student_t_hierarchy, CliError};

pub(super) fn run(args: Sbc<StudentTArgs>) -> Result<(), CliError> {
    let controls = args.controls();
    let prepared = student_t_hierarchy::prepare(args.model)?;
    let timeout_seconds = prepared.timeout_seconds;
    cross_backend::sbc(timeout_seconds, &args.out, |identity| {
        Ok(NumpyroStudentTSbcWorkerRequest::new(
            prepared.request,
            controls,
            identity.environment_lock_sha256,
            identity.worker_sha256,
            timeout_seconds,
        )?)
    })
}
