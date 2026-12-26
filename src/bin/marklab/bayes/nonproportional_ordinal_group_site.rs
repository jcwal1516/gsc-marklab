use super::cli_schema::{Fit, GroupContrast, NonproportionalOrdinalArgs};
use super::worker_identity;
use super::Prepared;
use super::{ordinal_group_site_hierarchy::read_patients, publish_json, CliError};
use marklab_bayes::{
    json_sha256, NonproportionalOrdinalGroupSiteInputIdentity, NonproportionalOrdinalGroupSiteSpec,
    NonproportionalOrdinalGroupSiteWorkerRequest, NonproportionalOrdinalGroupSiteWorkerResult,
};

pub(super) fn run(a: Fit<NonproportionalOrdinalArgs>) -> Result<(), CliError> {
    let prepared = prepare(a.model)?;
    let result = execute(&prepared)?;
    publish_json(
        &a.out,
        &result.into_result(prepared.request, prepared.input_identity),
    )
}

const WORKER: &str = "marklab_pymc_nonproportional_ordinal_group_site_worker.py";

pub(crate) type PreparedNonproportionalOrdinalGroupSite = Prepared<
    NonproportionalOrdinalGroupSiteWorkerRequest,
    NonproportionalOrdinalGroupSiteInputIdentity,
>;

pub(crate) fn prepare(
    model: NonproportionalOrdinalArgs,
) -> Result<PreparedNonproportionalOrdinalGroupSite, CliError> {
    let NonproportionalOrdinalArgs {
        input: input_path,
        groups: GroupContrast {
            reference_group,
            comparison_group,
        },
        ordered_levels,
        cutpoint_prior_sd,
        site_intercept_sd_prior_sd,
        timeout_seconds,
        nuts,
    } = model;
    let sampling = nuts.spec();

    let bytes = super::read_input(&input_path, "nonproportional ordinal input exceeds 16 MiB")?;
    let patients = read_patients(&bytes, &ordered_levels, |outcome| {
        format!("outcome {outcome:?} is not ordered")
    })?;
    let root = &marklab::backend::python_backend_assets_root()?;
    let backend_identity = worker_identity(root, WORKER)?;
    let request = NonproportionalOrdinalGroupSiteWorkerRequest::new(
        NonproportionalOrdinalGroupSiteSpec {
            reference_group: reference_group.clone(),
            comparison_group: comparison_group.clone(),
            ordered_levels: ordered_levels.clone(),
            cutpoint_prior_sd,
            site_intercept_sd_prior_sd,
            patients,
        },
        sampling,
        backend_identity.environment_lock_sha256,
        backend_identity.worker_sha256,
        timeout_seconds,
    )?;
    let identity = NonproportionalOrdinalGroupSiteInputIdentity {
        path: input_path.display().to_string(),
        patient_data_sha256: json_sha256(&request.patients)?,
        patient_count: request.patients.len(),
        site_count: request.site_ids.len(),
        level_count: ordered_levels.len(),
        reference_patients: request
            .patients
            .iter()
            .filter(|p| p.group == reference_group)
            .count(),
        comparison_patients: request
            .patients
            .iter()
            .filter(|p| p.group == comparison_group)
            .count(),
    };
    Prepared::new(request, identity, timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedNonproportionalOrdinalGroupSite,
) -> Result<NonproportionalOrdinalGroupSiteWorkerResult, CliError> {
    prepared.execute_worker(
        WORKER,
        NonproportionalOrdinalGroupSiteWorkerResult::validate,
    )
}
