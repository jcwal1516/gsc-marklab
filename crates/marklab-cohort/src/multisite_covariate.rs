use std::collections::{BTreeMap, HashSet};

use super::{
    covariate::{standardize_columns, StandardizedColumns, MAXIMUM_NUISANCE_COVARIATES},
    inference_design::{is_group_a, validate_label_pair},
    multisite::at_site,
    multisite_spatial_inference,
    ols::{design_rows, OlsContext},
    CohortInferenceError, MultisiteInferenceResult, MultisiteInferenceSpec, SiteEffect,
    MAXIMUM_PATIENTS,
};

const MAXIMUM_MULTISITE_COVARIATE_WORK: usize = 100_000_000;

#[derive(Clone, Debug)]
pub struct MultisiteCovariatePatientRecord {
    pub patient_id: String,
    pub site_id: String,
    pub group: String,
    pub endpoint: f64,
    pub covariate_names: Vec<String>,
    pub covariates: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdjustedSitePatientContrast {
    pub site_id: String,
    pub group_a_count: usize,
    pub group_b_count: usize,
    pub effect: f64,
    pub standard_error: f64,
    pub residual_degrees_of_freedom: usize,
    pub covariate_centers: Vec<f64>,
    pub covariate_scales: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultisiteCovariateContrastResult {
    pub group_a: String,
    pub group_b: String,
    pub covariate_names: Vec<String>,
    pub sites: Vec<AdjustedSitePatientContrast>,
    pub pooled: MultisiteInferenceResult,
}

pub fn multisite_covariate_patient_contrast(
    records: &[MultisiteCovariatePatientRecord],
    group_a: &str,
    group_b: &str,
    spec: &MultisiteInferenceSpec,
) -> Result<MultisiteCovariateContrastResult, CohortInferenceError> {
    validate_label_pair(
        "multisite covariate group",
        group_a,
        group_b,
        "must be distinct exact non-empty labels",
    )?;
    if records.is_empty() || records.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "multisite covariate contrast requires 1 to {MAXIMUM_PATIENTS} patient rows"
        )));
    }
    let names = &records[0].covariate_names;
    if names.is_empty()
        || names.len() > MAXIMUM_NUISANCE_COVARIATES
        || names.iter().collect::<HashSet<_>>().len() != names.len()
    {
        return Err(CohortInferenceError::InvalidInput(
            "multisite nuisance names must be 1-32 exact unique bounded names".into(),
        ));
    }
    for name in names {
        crate::require_identifier("multisite nuisance name", name)?;
    }
    let mut patient_ids = HashSet::with_capacity(records.len());
    let mut grouped = BTreeMap::<&str, BTreeMap<&str, Row>>::new();
    for record in records {
        crate::require_identifier("multisite patient_id", &record.patient_id)?;
        crate::require_identifier("multisite site_id", &record.site_id)?;
        if !record.endpoint.is_finite()
            || record.covariate_names != *names
            || record.covariates.len() != names.len()
            || record.covariates.iter().any(|value| !value.is_finite())
        {
            return Err(CohortInferenceError::InvalidInput(
                "multisite covariate rows require exact IDs and one complete finite nuisance vector"
                    .into(),
            ));
        }
        if !patient_ids.insert(record.patient_id.as_str()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate multisite patient_id: {}",
                record.patient_id
            )));
        }
        let in_group_a = is_group_a(&record.patient_id, &record.group, group_a, group_b)?;
        grouped.entry(&record.site_id).or_default().insert(
            &record.patient_id,
            Row {
                endpoint: record.endpoint,
                group_a: in_group_a,
                covariates: record.covariates.clone(),
            },
        );
    }
    let full_columns = names.len() + 2;
    let solver_work = grouped
        .len()
        .checked_mul(full_columns.pow(3))
        .ok_or_else(work_limit_error)?;
    let work = records
        .len()
        .checked_mul(full_columns)
        .and_then(|value| value.checked_mul(full_columns))
        .and_then(|value| value.checked_add(solver_work))
        .ok_or_else(work_limit_error)?;
    if work > MAXIMUM_MULTISITE_COVARIATE_WORK {
        return Err(work_limit_error());
    }

    let mut sites = Vec::with_capacity(grouped.len());
    let mut effects = Vec::with_capacity(grouped.len());
    for (site_id, rows) in grouped {
        let rows = rows.into_values().collect::<Vec<_>>();
        let group_a_count = rows.iter().filter(|row| row.group_a).count();
        let group_b_count = rows.len() - group_a_count;
        if group_a_count < 2 || group_b_count < 2 {
            return Err(CohortInferenceError::InvalidInput(format!(
                "site {site_id}: each group must contain at least two patients"
            )));
        }
        let StandardizedColumns {
            centers,
            scales,
            mut columns,
        } = standardize_columns(
            rows.iter().map(|row| row.covariates.as_slice()),
            names.len(),
            |index| {
                format!(
                    "site {site_id}: nuisance covariate {:?} must vary",
                    names[index]
                )
            },
        )?;
        columns.insert(0, vec![1.0; rows.len()]);
        columns.push(rows.iter().map(|row| f64::from(row.group_a)).collect());
        let outcomes = rows.iter().map(|row| row.endpoint).collect::<Vec<_>>();
        let fit = OlsContext::Covariate
            .fit(&design_rows(&columns), &outcomes, Some(full_columns - 1), 0)
            .map_err(|error| at_site(site_id, error))?;
        sites.push(AdjustedSitePatientContrast {
            site_id: site_id.to_owned(),
            group_a_count,
            group_b_count,
            effect: fit.target_coefficient,
            standard_error: fit.target_standard_error,
            residual_degrees_of_freedom: fit.residual_degrees_of_freedom,
            covariate_centers: centers,
            covariate_scales: scales,
        });
        effects.push(SiteEffect {
            site_id: site_id.to_owned(),
            effect: fit.target_coefficient,
            standard_error: fit.target_standard_error,
            patient_count: rows.len(),
        });
    }
    let pooled = multisite_spatial_inference(&effects, spec)?;
    Ok(MultisiteCovariateContrastResult {
        group_a: group_a.to_owned(),
        group_b: group_b.to_owned(),
        covariate_names: names.clone(),
        sites,
        pooled,
    })
}

#[derive(Clone)]
struct Row {
    endpoint: f64,
    group_a: bool,
    covariates: Vec<f64>,
}

fn work_limit_error() -> CohortInferenceError {
    CohortInferenceError::InvalidInput(format!(
        "multisite covariate OLS work exceeds the {MAXIMUM_MULTISITE_COVARIATE_WORK}-unit limit"
    ))
}
