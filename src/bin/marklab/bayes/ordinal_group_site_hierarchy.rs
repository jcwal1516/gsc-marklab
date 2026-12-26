use std::collections::BTreeMap;

use marklab_bayes::{
    json_sha256, OrdinalGroupSiteHierarchyInputIdentity, OrdinalGroupSiteHierarchySpec,
    OrdinalGroupSiteHierarchyWorkerRequest, OrdinalGroupSiteHierarchyWorkerResult,
    OrdinalGroupSitePatientData,
};
use serde::Deserialize;

use super::cli_schema::{Fit, GroupContrast, OrdinalSiteArgs};
use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatientRow {
    patient_id: String,
    site_id: String,
    group: String,
    outcome: String,
}

pub(super) fn run(args: Fit<OrdinalSiteArgs>) -> Result<(), CliError> {
    let prepared = prepare(args.model)?;
    let result = execute(&prepared)?;
    publish_json(
        &args.out,
        &result.into_result(prepared.request, prepared.input_identity),
    )
}

const WORKER: &str = "marklab_pymc_ordinal_group_site_hierarchy_worker.py";

pub(crate) type PreparedOrdinalGroupSiteHierarchy =
    Prepared<OrdinalGroupSiteHierarchyWorkerRequest, OrdinalGroupSiteHierarchyInputIdentity>;

pub(crate) fn prepare(
    model: OrdinalSiteArgs,
) -> Result<PreparedOrdinalGroupSiteHierarchy, CliError> {
    let OrdinalSiteArgs {
        input: input_path,
        groups: GroupContrast {
            reference_group,
            comparison_group,
        },
        ordered_levels,
        cutpoint_prior_sd,
        group_effect_prior_sd,
        site_intercept_sd_prior_sd,
        site_group_slope_sd_prior_sd,
        timeout_seconds,
        nuts,
    } = model;
    let sampling = nuts.spec();

    let input_bytes =
        super::read_input(&input_path, "ordinal site hierarchy input exceeds 16 MiB")?;
    let patients = read_patients(&input_bytes, &ordered_levels, |outcome| {
        format!("ordinal site hierarchy outcome {outcome:?} is not in --ordered-levels")
    })?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = OrdinalGroupSiteHierarchyWorkerRequest::new(
        OrdinalGroupSiteHierarchySpec {
            reference_group: reference_group.clone(),
            comparison_group: comparison_group.clone(),
            ordered_levels: ordered_levels.clone(),
            cutpoint_prior_sd,
            group_effect_prior_sd,
            site_intercept_sd_prior_sd,
            site_group_slope_sd_prior_sd,
            patients,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input_identity = OrdinalGroupSiteHierarchyInputIdentity {
        path: input_path.display().to_string(),
        patient_data_sha256: json_sha256(&request.patients)?,
        patient_count: request.patients.len(),
        site_count: request.site_ids.len(),
        level_count: ordered_levels.len(),
        reference_patients: request
            .patients
            .iter()
            .filter(|patient| patient.group == reference_group)
            .count(),
        comparison_patients: request
            .patients
            .iter()
            .filter(|patient| patient.group == comparison_group)
            .count(),
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(super) fn level_codes(ordered_levels: &[String]) -> BTreeMap<&str, u32> {
    ordered_levels
        .iter()
        .enumerate()
        .map(|(index, level)| (level.as_str(), index as u32))
        .collect()
}

pub(super) fn read_patients(
    bytes: &[u8],
    ordered_levels: &[String],
    unknown_outcome_message: impl Fn(&str) -> String,
) -> Result<Vec<OrdinalGroupSitePatientData>, CliError> {
    let level_codes = level_codes(ordered_levels);
    csv::Reader::from_reader(bytes)
        .deserialize::<PatientRow>()
        .map(|row| {
            let row = row?;
            let outcome_code = *level_codes
                .get(row.outcome.as_str())
                .ok_or_else(|| CliError::Input(unknown_outcome_message(&row.outcome)))?;
            Ok(OrdinalGroupSitePatientData {
                patient_id: row.patient_id,
                site_id: row.site_id,
                group: row.group,
                outcome_code,
            })
        })
        .collect()
}

pub(crate) fn execute(
    prepared: &PreparedOrdinalGroupSiteHierarchy,
) -> Result<OrdinalGroupSiteHierarchyWorkerResult, CliError> {
    prepared.execute_worker(WORKER, OrdinalGroupSiteHierarchyWorkerResult::validate)
}
