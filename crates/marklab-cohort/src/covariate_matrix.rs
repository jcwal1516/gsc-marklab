use super::{
    covariate::{canonical_rows, fit_covariates, validate_nuisance_names, validate_spec, Row},
    ols::permuted_fit_work,
    CohortInferenceError, CovariatePermutationSpec, InferenceDesign, PatientExchangeabilityBlock,
    PermutationAlternative, MAXIMUM_PATIENTS,
};

// A p-value near 1e-5 needs hundreds of thousands of permutations. Streaming them
// keeps memory proportional to patients × columns.
const MAXIMUM_COVARIATE_MATRIX_WORK: usize = 10_000_000_000;

#[derive(Clone, Debug)]
pub struct CovariateMatrixPatientRecord {
    pub patient_id: String,
    pub group: String,
    pub outcome: f64,
    pub covariate_names: Vec<String>,
    pub covariates: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CovariateMatrixPermutationResult {
    pub inference_design: InferenceDesign,
    pub blocked: bool,
    pub block_count: usize,
    pub patient_count: usize,
    pub group_a_count: usize,
    pub group_b_count: usize,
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

pub fn patient_covariate_matrix_freedman_lane(
    records: &[CovariateMatrixPatientRecord],
    spec: &CovariatePermutationSpec,
) -> Result<CovariateMatrixPermutationResult, CohortInferenceError> {
    execute(records, None, spec)
}

pub fn patient_blocked_covariate_matrix_freedman_lane(
    records: &[CovariateMatrixPatientRecord],
    assignments: &[PatientExchangeabilityBlock],
    spec: &CovariatePermutationSpec,
) -> Result<CovariateMatrixPermutationResult, CohortInferenceError> {
    execute(records, Some(assignments), spec)
}

fn execute(
    records: &[CovariateMatrixPatientRecord],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &CovariatePermutationSpec,
) -> Result<CovariateMatrixPermutationResult, CohortInferenceError> {
    validate_spec(spec)?;
    if records.len() < 6 || records.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "covariate-matrix inference requires 6 to {MAXIMUM_PATIENTS} patients"
        )));
    }
    let names = &records[0].covariate_names;
    validate_nuisance_names("covariate", names)?;
    let (rows, group_a_count) = canonical_rows(
        spec,
        records.iter().map(|record| {
            crate::require_identifier("patient_id", &record.patient_id)?;
            if !record.outcome.is_finite()
                || record.covariate_names != *names
                || record.covariates.len() != names.len()
                || record.covariates.iter().any(|value| !value.is_finite())
            {
                return Err(CohortInferenceError::InvalidInput(
                    "every patient requires one exact finite complete nuisance vector".into(),
                ));
            }
            Ok(Row {
                patient_id: &record.patient_id,
                group: &record.group,
                outcome: record.outcome,
                covariates: &record.covariates,
            })
        }),
    )?;
    if permuted_fit_work(rows.len(), names.len() + 2, spec.permutations)
        .is_none_or(|work| work > MAXIMUM_COVARIATE_MATRIX_WORK)
    {
        return Err(CohortInferenceError::InvalidInput(format!(
            "covariate-matrix OLS permutation work exceeds the {MAXIMUM_COVARIATE_MATRIX_WORK}-unit limit"
        )));
    }

    let adjusted = fit_covariates(&rows, Some(names), assignments, spec)?;
    let observed = adjusted.fit.observed;
    Ok(CovariateMatrixPermutationResult {
        blocked: assignments.is_some(),
        block_count: assignments.map_or(0, |_| adjusted.design.block_count()),
        inference_design: adjusted.design,
        patient_count: rows.len(),
        group_a_count,
        group_b_count: rows.len() - group_a_count,
        group_a: spec.group_a.clone(),
        group_b: spec.group_b.clone(),
        covariate_names: names.clone(),
        covariate_centers: adjusted.centers,
        covariate_scales: adjusted.scales,
        reduced_model_columns: adjusted.reduced_columns,
        full_model_columns: adjusted.reduced_columns + 1,
        residual_degrees_of_freedom: observed.residual_degrees_of_freedom,
        effect_group_a_minus_group_b: observed.target_coefficient,
        target_standard_error: observed.target_standard_error,
        studentized_statistic: observed.target_statistic,
        p_value: adjusted.fit.p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
        alternative: spec.alternative,
    })
}
