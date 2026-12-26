use std::path::PathBuf;

use marklab_cohort::{
    multisite_covariate_patient_contrast, multisite_patient_contrast, multisite_spatial_inference,
    MultisiteCovariateContrastResult, MultisiteCovariatePatientRecord, MultisiteEffectModel,
    MultisiteInferenceResult, MultisiteInferenceSpec, MultisitePatientContrastResult,
    MultisitePatientEndpoint, SiteEffect,
};
use serde::{Deserialize, Serialize};

use super::{
    input::{csv_rows, group_covariates, open_input_file, read_input_file},
    publication::publish_json,
    CohortError, MultisiteContrastArgs, MultisiteInferenceArgs,
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CsvRow {
    site_id: String,
    effect: f64,
    standard_error: f64,
    patient_count: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PatientCsvRow {
    patient_id: String,
    site_id: String,
    group: String,
    endpoint: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CovariateCsvRow {
    patient_id: String,
    site_id: String,
    group: String,
    endpoint: f64,
    covariate: String,
    value: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Output {
    pub(crate) format: String,
    pub(crate) version: u32,
    pub(crate) model: String,
    pub(crate) site_count: usize,
    pub(crate) total_patient_count: usize,
    pub(crate) pooled_effect: f64,
    pub(crate) pooled_standard_error: f64,
    pub(crate) confidence_interval: [f64; 2],
    pub(crate) prediction_interval: Option<[f64; 2]>,
    pub(crate) heterogeneity: Heterogeneity,
    pub(crate) leave_one_site_out: Vec<Sensitivity>,
    pub(crate) alpha: f64,
    pub(crate) claim_status: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Heterogeneity {
    pub(crate) tau_squared: f64,
    pub(crate) q: f64,
    pub(crate) degrees_of_freedom: usize,
    pub(crate) p_value: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Sensitivity {
    pub(crate) omitted_site_id: String,
    pub(crate) pooled_effect: f64,
    pub(crate) pooled_standard_error: f64,
    pub(crate) tau_squared: f64,
}

pub(super) fn run(args: MultisiteInferenceArgs) -> Result<(), CohortError> {
    let MultisiteInferenceArgs {
        input,
        model,
        alpha,
        out,
    } = args;
    let sites = read_sites(&input)?;
    let result = multisite_spatial_inference(
        &sites,
        &MultisiteInferenceSpec {
            model: model.into(),
            alpha,
        },
    )?;
    publish_json(&out, &Output::from(result))
}

pub(super) fn run_patient_contrast(args: MultisiteContrastArgs) -> Result<(), CohortError> {
    let MultisiteContrastArgs {
        input,
        group_a,
        group_b,
        model,
        alpha,
        out,
    } = args;
    let records = read_patient_records(&input)?;
    let result = multisite_patient_contrast(
        &records,
        &group_a,
        &group_b,
        &MultisiteInferenceSpec {
            model: model.into(),
            alpha,
        },
    )?;
    publish_json(&out, &PatientContrastOutput::from_result(input, result))
}

pub(super) fn run_covariate_contrast(args: MultisiteContrastArgs) -> Result<(), CohortError> {
    let MultisiteContrastArgs {
        input,
        group_a,
        group_b,
        model,
        alpha,
        out,
    } = args;
    let records = read_covariate_records(&input)?;
    let result = multisite_covariate_patient_contrast(
        &records,
        &group_a,
        &group_b,
        &MultisiteInferenceSpec {
            model: model.into(),
            alpha,
        },
    )?;
    publish_json(&out, &CovariateContrastOutput::from_result(input, result))
}

impl From<MultisiteInferenceResult> for Output {
    fn from(result: MultisiteInferenceResult) -> Self {
        Self {
            format: "marklab.cohort_multisite_inference".into(),
            version: 1,
            model: match result.model {
                MultisiteEffectModel::FixedEffect => "fixed_effect".into(),
                MultisiteEffectModel::RandomEffectsReml => "random_effects_reml".into(),
            },
            site_count: result.site_count,
            total_patient_count: result.total_patient_count,
            pooled_effect: result.pooled_effect,
            pooled_standard_error: result.pooled_standard_error,
            confidence_interval: result.confidence_interval,
            prediction_interval: result.prediction_interval,
            heterogeneity: Heterogeneity {
                tau_squared: result.tau_squared,
                q: result.heterogeneity_q,
                degrees_of_freedom: result.heterogeneity_degrees_of_freedom,
                p_value: result.heterogeneity_p_value,
            },
            leave_one_site_out: result
                .leave_one_site_out
                .into_iter()
                .map(|row| Sensitivity {
                    omitted_site_id: row.omitted_site_id,
                    pooled_effect: row.pooled_effect,
                    pooled_standard_error: row.pooled_standard_error,
                    tau_squared: row.tau_squared,
                })
                .collect(),
            alpha: result.alpha,
            claim_status: "experimental_site_summary_meta_analysis".into(),
        }
    }
}

fn read_sites(path: &std::path::Path) -> Result<Vec<SiteEffect>, CohortError> {
    csv_rows::<CsvRow>(
        open_input_file(path, Some("multisite input"))?,
        &["site_id", "effect", "standard_error", "patient_count"],
    )?
    .map(|row| {
        let row = row?;
        Ok(SiteEffect {
            site_id: row.site_id,
            effect: row.effect,
            standard_error: row.standard_error,
            patient_count: row.patient_count,
        })
    })
    .collect()
}

fn read_patient_records(
    path: &std::path::Path,
) -> Result<Vec<MultisitePatientEndpoint>, CohortError> {
    csv_rows::<PatientCsvRow>(
        open_input_file(path, Some("multisite patient input"))?,
        &["patient_id", "site_id", "group", "endpoint"],
    )?
    .map(|row| {
        let row = row?;
        Ok(MultisitePatientEndpoint {
            patient_id: row.patient_id,
            site_id: row.site_id,
            group: row.group,
            endpoint: row.endpoint,
        })
    })
    .collect()
}

fn read_covariate_records(
    path: &std::path::Path,
) -> Result<Vec<MultisiteCovariatePatientRecord>, CohortError> {
    let bytes = read_input_file(path, Some("multisite covariate input"))?;
    read_covariate_records_from_bytes(&bytes)
}

pub(crate) fn read_covariate_records_from_bytes(
    bytes: &[u8],
) -> Result<Vec<MultisiteCovariatePatientRecord>, CohortError> {
    let columns = [
        "patient_id",
        "site_id",
        "group",
        "endpoint",
        "covariate",
        "value",
    ];
    let grouped = group_covariates(
        csv_rows::<CovariateCsvRow>(bytes, &columns)?,
        "site, group, or endpoint",
        |row| {
            let fixed = (row.site_id, row.group, row.endpoint.to_bits());
            (row.patient_id, fixed, row.covariate, row.value)
        },
    )?;
    Ok(grouped
        .into_iter()
        .map(|(patient_id, ((site_id, group, endpoint), covariates))| {
            MultisiteCovariatePatientRecord {
                patient_id,
                site_id,
                group,
                endpoint: f64::from_bits(endpoint),
                covariates: covariates.values().copied().collect(),
                covariate_names: covariates.into_keys().collect(),
            }
        })
        .collect())
}

#[derive(Debug, Serialize)]
struct PatientContrastOutput {
    format: &'static str,
    version: u32,
    input: PathBuf,
    design: PatientContrastDesign,
    groups: PatientGroupLabels,
    sites: Vec<PatientSiteOutput>,
    pooled: Output,
}

#[derive(Debug, Serialize)]
struct PatientContrastDesign {
    randomization_unit: &'static str,
    site_effect: &'static str,
    standard_error: &'static str,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PatientGroupLabels {
    pub(crate) group_a: String,
    pub(crate) group_b: String,
}

#[derive(Debug, Serialize)]
struct PatientSiteOutput {
    site_id: String,
    group_a_patients: usize,
    group_b_patients: usize,
    group_a_mean: f64,
    group_b_mean: f64,
    effect: f64,
    standard_error: f64,
}

impl PatientContrastOutput {
    fn from_result(input: PathBuf, result: MultisitePatientContrastResult) -> Self {
        Self {
            format: "marklab.cohort_multisite_patient_contrast",
            version: 1,
            input,
            design: PatientContrastDesign {
                randomization_unit: "patient",
                site_effect: "group_a_minus_group_b",
                standard_error: "welch_independent_groups",
            },
            groups: PatientGroupLabels {
                group_a: result.group_a,
                group_b: result.group_b,
            },
            sites: result
                .sites
                .into_iter()
                .map(|site| PatientSiteOutput {
                    site_id: site.site_id,
                    group_a_patients: site.group_a_count,
                    group_b_patients: site.group_b_count,
                    group_a_mean: site.group_a_mean,
                    group_b_mean: site.group_b_mean,
                    effect: site.effect,
                    standard_error: site.standard_error,
                })
                .collect(),
            pooled: Output::from(result.pooled),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CovariateContrastOutput {
    pub(crate) format: String,
    pub(crate) version: u32,
    pub(crate) input: PathBuf,
    pub(crate) design: CovariateContrastDesign,
    pub(crate) groups: PatientGroupLabels,
    pub(crate) covariates: CovariateNames,
    pub(crate) sites: Vec<CovariateSiteOutput>,
    pub(crate) pooled: Output,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CovariateContrastDesign {
    pub(crate) population_unit: String,
    pub(crate) site_effect: String,
    pub(crate) standard_error: String,
    pub(crate) nuisance_transform: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CovariateNames {
    pub(crate) names: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CovariateSiteOutput {
    pub(crate) site_id: String,
    pub(crate) group_a_patients: usize,
    pub(crate) group_b_patients: usize,
    pub(crate) effect: f64,
    pub(crate) standard_error: f64,
    pub(crate) residual_degrees_of_freedom: usize,
    pub(crate) covariate_centers: Vec<f64>,
    pub(crate) covariate_scales: Vec<f64>,
}

impl CovariateContrastOutput {
    pub(crate) fn from_result(input: PathBuf, result: MultisiteCovariateContrastResult) -> Self {
        Self {
            format: "marklab.cohort_multisite_covariate_contrast".into(),
            version: 1,
            input,
            design: CovariateContrastDesign {
                population_unit: "patient".into(),
                site_effect: "adjusted_group_a_indicator".into(),
                standard_error: "within_site_ols".into(),
                nuisance_transform: "within_site_center_and_max_absolute_deviation_scale".into(),
            },
            groups: PatientGroupLabels {
                group_a: result.group_a,
                group_b: result.group_b,
            },
            covariates: CovariateNames {
                names: result.covariate_names,
            },
            sites: result
                .sites
                .into_iter()
                .map(|site| CovariateSiteOutput {
                    site_id: site.site_id,
                    group_a_patients: site.group_a_count,
                    group_b_patients: site.group_b_count,
                    effect: site.effect,
                    standard_error: site.standard_error,
                    residual_degrees_of_freedom: site.residual_degrees_of_freedom,
                    covariate_centers: site.covariate_centers,
                    covariate_scales: site.covariate_scales,
                })
                .collect(),
            pooled: Output::from(result.pooled),
        }
    }
}
