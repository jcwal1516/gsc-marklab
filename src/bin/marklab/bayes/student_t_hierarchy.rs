use marklab_bayes::{
    json_sha256, GaussianHierarchyInputIdentity, StudentTHierarchySpec,
    StudentTHierarchyWorkerRequest, StudentTHierarchyWorkerResult,
};

use super::cli_schema::{Fit, StudentTArgs};
use super::cross_backend::checked_model_args;
use super::worker_identity;
use super::Prepared;
use super::{hierarchical, publish_json, CliError};

pub(super) fn run(args: Fit<StudentTArgs>) -> Result<(), CliError> {
    let Fit {
        model,
        out: output_path,
    } = args;
    let prepared = prepare(model)?;
    let result = execute(&prepared)?;
    publish_json(
        &output_path,
        &result.into_result(prepared.request, prepared.input_identity),
    )
}

const WORKER: &str = "marklab_pymc_student_t_hierarchy_worker.py";

pub(crate) type PreparedStudentTHierarchy =
    Prepared<StudentTHierarchyWorkerRequest, GaussianHierarchyInputIdentity>;

checked_model_args!(
    StudentTArgs,
    StudentTHierarchy,
    PreparedStudentTHierarchy,
    |self| prepare(self),
    {
        "global_sd" => global_prior_sd,
        "between_sd" => between_patient_sd_prior,
        "observation_sd" => observation_sd_prior,
        "degrees_of_freedom_rate" => degrees_of_freedom_excess_rate,
    }
);

pub(crate) fn prepare(model: StudentTArgs) -> Result<PreparedStudentTHierarchy, CliError> {
    let StudentTArgs {
        input: input_path,
        global_prior_mean,
        global_prior_sd,
        between_patient_sd_prior,
        observation_sd_prior,
        degrees_of_freedom_excess_rate,
        nuts,
        timeout_seconds,
    } = model;
    let sampling = nuts.spec();
    let patients = hierarchical::read_patients(&input_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = StudentTHierarchyWorkerRequest::new(
        StudentTHierarchySpec {
            global_prior_mean,
            global_prior_sd,
            between_patient_sd_prior,
            observation_sd_prior,
            degrees_of_freedom_excess_rate,
            patients,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input_identity = GaussianHierarchyInputIdentity {
        path: input_path.display().to_string(),
        patients: request.patients.len(),
        observations: request.observation_count(),
        patient_data_sha256: json_sha256(&request.patients)?,
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedStudentTHierarchy,
) -> Result<StudentTHierarchyWorkerResult, CliError> {
    prepared.request.check_result_size()?;
    prepared.execute_worker(WORKER, StudentTHierarchyWorkerResult::validate)
}
