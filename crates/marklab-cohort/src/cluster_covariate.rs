use std::collections::{BTreeMap, HashSet};

use super::{
    covariate::{
        column_magnitudes, standardize_columns, validate_nuisance_names, validate_spec,
        StandardizedColumns,
    },
    freedman_lane,
    inference_design::{design_error, is_group_a},
    numeric::{largest_magnitude, stable_mean},
    ols::permuted_fit_work,
    CohortInferenceError, CovariatePermutationSpec, InferenceDesign, PermutationAlternative,
    MAXIMUM_PATIENTS,
};

const CLUSTER_COVARIATE_NAMESPACE: u64 = 0x636c_7573_636f_765f;
const MAXIMUM_CLUSTER_COVARIATE_WORK: usize = 100_000_000;

#[derive(Clone, Debug)]
pub struct ClusterCovariatePatientRecord {
    pub patient_id: String,
    pub cluster_id: String,
    pub group: String,
    pub outcome: f64,
    pub covariate_names: Vec<String>,
    pub covariates: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClusterCovariatePermutationResult {
    pub inference_design: InferenceDesign,
    pub patient_count: usize,
    pub cluster_count: usize,
    pub group_a_cluster_count: usize,
    pub group_b_cluster_count: usize,
    pub group_a: String,
    pub group_b: String,
    pub covariate_names: Vec<String>,
    pub covariate_centers: Vec<f64>,
    pub covariate_scales: Vec<f64>,
    pub reduced_model_columns: usize,
    pub full_model_columns: usize,
    pub residual_degrees_of_freedom: usize,
    pub effect_group_a_minus_group_b: f64,
    pub target_standard_error: f64,
    pub studentized_statistic: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

pub fn cluster_covariate_matrix_freedman_lane(
    records: &[ClusterCovariatePatientRecord],
    spec: &CovariatePermutationSpec,
) -> Result<ClusterCovariatePermutationResult, CohortInferenceError> {
    validate_spec(spec)?;
    let clusters = canonical_cluster_summaries(records, spec)?;
    let names = &records[0].covariate_names;
    if permuted_fit_work(clusters.len(), names.len() + 2, spec.permutations)
        .is_none_or(|work| work > MAXIMUM_CLUSTER_COVARIATE_WORK)
    {
        return Err(CohortInferenceError::InvalidInput(format!(
            "cluster covariate OLS permutation work exceeds the {MAXIMUM_CLUSTER_COVARIATE_WORK}-unit limit"
        )));
    }

    let outcomes = clusters.iter().map(|row| row.outcome).collect::<Vec<_>>();
    let StandardizedColumns {
        centers,
        scales,
        mut columns,
    } = standardize_columns(
        clusters.iter().map(|row| row.covariates.as_slice()),
        names.len(),
        |index| {
            format!(
                "cluster nuisance covariate {:?} must vary on a finite numerical scale",
                names[index]
            )
        },
    )?;
    columns.insert(0, vec![1.0; clusters.len()]);
    let mut column_magnitudes = column_magnitudes(
        records.iter().map(|record| record.covariates.as_slice()),
        &scales,
    );
    column_magnitudes.insert(0, 1.0);
    let outcome_magnitude = largest_magnitude(records.iter().map(|record| record.outcome));
    let group = clusters
        .iter()
        .map(|row| f64::from(row.group_a))
        .collect::<Vec<_>>();
    let design = InferenceDesign::cluster_covariate_residual_permutation(
        clusters.len(),
        spec.permutations,
        spec.seed,
        CLUSTER_COVARIATE_NAMESPACE,
        spec.alternative,
    )
    .map_err(design_error)?;
    let reduced_model_columns = columns.len();
    let magnitudes = (column_magnitudes, outcome_magnitude);
    let fit = freedman_lane::fit(&outcomes, columns, magnitudes, group, 0, &design)?;
    let observed = fit.observed;
    let group_a_cluster_count = clusters.iter().filter(|row| row.group_a).count();
    Ok(ClusterCovariatePermutationResult {
        inference_design: design,
        patient_count: records.len(),
        cluster_count: clusters.len(),
        group_a_cluster_count,
        group_b_cluster_count: clusters.len() - group_a_cluster_count,
        group_a: spec.group_a.clone(),
        group_b: spec.group_b.clone(),
        covariate_names: names.clone(),
        covariate_centers: centers,
        covariate_scales: scales,
        reduced_model_columns,
        full_model_columns: reduced_model_columns + 1,
        residual_degrees_of_freedom: observed.residual_degrees_of_freedom,
        effect_group_a_minus_group_b: observed.target_coefficient,
        target_standard_error: observed.target_standard_error,
        studentized_statistic: observed.target_statistic,
        p_value: fit.p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
        alternative: spec.alternative,
    })
}

#[derive(Clone)]
struct PatientRow {
    outcome: f64,
    covariates: Vec<f64>,
}

struct ClusterRows {
    group_a: bool,
    patients: BTreeMap<String, PatientRow>,
}

struct ClusterSummary {
    group_a: bool,
    outcome: f64,
    covariates: Vec<f64>,
}

fn canonical_cluster_summaries(
    records: &[ClusterCovariatePatientRecord],
    spec: &CovariatePermutationSpec,
) -> Result<Vec<ClusterSummary>, CohortInferenceError> {
    if records.is_empty() || records.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "cluster-covariate inference requires 1 to {MAXIMUM_PATIENTS} patient rows"
        )));
    }
    let names = &records[0].covariate_names;
    validate_nuisance_names("cluster covariate", names)?;
    let mut patient_ids = HashSet::with_capacity(records.len());
    let mut clusters = BTreeMap::<String, ClusterRows>::new();
    for record in records {
        crate::require_identifier("cluster patient_id", &record.patient_id)?;
        crate::require_identifier("cluster_id", &record.cluster_id)?;
        if !record.outcome.is_finite()
            || record.covariate_names != *names
            || record.covariates.len() != names.len()
            || record.covariates.iter().any(|value| !value.is_finite())
        {
            return Err(CohortInferenceError::InvalidInput(
                "every cluster patient requires exact IDs and one complete finite nuisance vector"
                    .into(),
            ));
        }
        if !patient_ids.insert(record.patient_id.as_str()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate cluster patient_id: {}",
                record.patient_id
            )));
        }
        let group_a = is_group_a(
            &record.patient_id,
            &record.group,
            &spec.group_a,
            &spec.group_b,
        )?;
        let cluster = clusters
            .entry(record.cluster_id.clone())
            .or_insert_with(|| ClusterRows {
                group_a,
                patients: BTreeMap::new(),
            });
        if cluster.group_a != group_a {
            return Err(CohortInferenceError::InvalidInput(format!(
                "cluster {} contains conflicting group labels",
                record.cluster_id
            )));
        }
        cluster.patients.insert(
            record.patient_id.clone(),
            PatientRow {
                outcome: record.outcome,
                covariates: record.covariates.clone(),
            },
        );
    }
    let mut summaries = Vec::with_capacity(clusters.len());
    for cluster in clusters.into_values() {
        let outcomes = cluster
            .patients
            .values()
            .map(|row| row.outcome)
            .collect::<Vec<_>>();
        let mut covariates = Vec::with_capacity(names.len());
        for column in 0..names.len() {
            let values = cluster
                .patients
                .values()
                .map(|row| row.covariates[column])
                .collect::<Vec<_>>();
            covariates.push(stable_mean(&values)?);
        }
        summaries.push(ClusterSummary {
            group_a: cluster.group_a,
            outcome: stable_mean(&outcomes)?,
            covariates,
        });
    }
    let group_a_count = summaries.iter().filter(|row| row.group_a).count();
    if group_a_count < 2 || summaries.len() - group_a_count < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "each group must contain at least two independent clusters".into(),
        ));
    }
    Ok(summaries)
}
