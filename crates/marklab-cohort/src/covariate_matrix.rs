use std::collections::HashSet;

use super::{
    covariate::{canonical_rows, fit_covariates, validate_spec, Row},
    CohortInferenceError, CovariatePermutationSpec, InferenceDesign, PatientExchangeabilityBlock,
    PermutationAlternative, MAXIMUM_PATIENTS,
};

const MAXIMUM_NUISANCE_COVARIATES: usize = 32;
// CPU only: permutations are generated and fitted one at a time, so memory stays O(patients x columns).
// 1e10 admits hundreds of thousands of permutations for typical cohort designs, the
// resolution that permutation p-values near 1e-5 need.
const MAXIMUM_COVARIATE_MATRIX_WORK: usize = 10_000_000_000;

/// One independent patient with an exact ordered nuisance-covariate vector.
#[derive(Clone, Debug)]
pub struct CovariateMatrixPatientRecord {
    /// Stable patient identifier.
    pub patient_id: String,
    /// Exact declared group label.
    pub group: String,
    /// Finite scalar outcome.
    pub outcome: f64,
    /// Exact ordered nuisance-column names shared by every patient.
    pub covariate_names: Vec<String>,
    /// Finite nuisance values aligned to `covariate_names`.
    pub covariates: Vec<f64>,
}

/// Multiple-covariate whole-patient residual-permutation result.
#[derive(Clone, Debug, PartialEq)]
pub struct CovariateMatrixPermutationResult {
    /// Exact residual-permutation design.
    pub inference_design: InferenceDesign,
    /// Whether residuals were restricted within exact patient blocks.
    pub blocked: bool,
    /// Exact block count, or zero for the unblocked path.
    pub block_count: usize,
    /// Total independent patient count.
    pub patient_count: usize,
    /// Group A patient count.
    pub group_a_count: usize,
    /// Group B patient count.
    pub group_b_count: usize,
    /// Exact first group label.
    pub group_a: String,
    /// Exact second group label.
    pub group_b: String,
    /// Exact ordered nuisance-column names.
    pub covariate_names: Vec<String>,
    /// Deterministic column centers.
    pub covariate_centers: Vec<f64>,
    /// Positive deterministic max-absolute-deviation column scales.
    pub covariate_scales: Vec<f64>,
    /// Reduced-model column count: intercept plus nuisance columns, plus one indicator per block after the
    /// first when blocked.
    pub reduced_model_columns: usize,
    /// Full-model column count: reduced columns plus group indicator.
    pub full_model_columns: usize,
    /// Full-model residual degrees of freedom.
    pub residual_degrees_of_freedom: usize,
    /// Adjusted group-A-minus-group-B coefficient; within blocks when blocked.
    pub effect_group_a_minus_group_b: f64,
    /// Standard error of the adjusted group coefficient.
    pub target_standard_error: f64,
    /// Studentized adjusted group coefficient.
    pub studentized_statistic: f64,
    /// Inclusive-plus-one residual-permutation p-value.
    pub p_value: f64,
    /// Requested replicate count.
    pub permutations_requested: usize,
    /// Base seed.
    pub seed: u64,
    /// Prespecified alternative.
    pub alternative: PermutationAlternative,
}

/// Adjust a patient group contrast for an exact fixed nuisance-covariate matrix.
pub fn patient_covariate_matrix_freedman_lane(
    records: &[CovariateMatrixPatientRecord],
    spec: &CovariatePermutationSpec,
) -> Result<CovariateMatrixPermutationResult, CohortInferenceError> {
    execute(records, None, spec)
}

/// Restrict nuisance-matrix residual movement within exact patient-ID-keyed blocks, with block fixed effects
/// in the model so the effect and the p-value describe the same within-block contrast.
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
    if names.is_empty() || names.len() > MAXIMUM_NUISANCE_COVARIATES {
        return Err(CohortInferenceError::InvalidInput(format!(
            "covariate matrix requires 1 to {MAXIMUM_NUISANCE_COVARIATES} nuisance columns"
        )));
    }
    for name in names {
        crate::require_identifier("covariate name", name)?;
    }
    if names.iter().collect::<HashSet<_>>().len() != names.len() {
        return Err(CohortInferenceError::InvalidInput(
            "covariate names must be unique".into(),
        ));
    }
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
    let full_columns = names.len() + 2;
    let per_fit = rows
        .len()
        .checked_mul(full_columns)
        .and_then(|value| value.checked_mul(full_columns))
        .and_then(|value| value.checked_add(full_columns.pow(3)))
        .ok_or_else(work_limit_error)?;
    let work = per_fit
        .checked_mul(spec.permutations + 2)
        .ok_or_else(work_limit_error)?;
    if work > MAXIMUM_COVARIATE_MATRIX_WORK {
        return Err(work_limit_error());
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

fn work_limit_error() -> CohortInferenceError {
    CohortInferenceError::InvalidInput(format!(
        "covariate-matrix OLS permutation work exceeds the {MAXIMUM_COVARIATE_MATRIX_WORK}-unit limit"
    ))
}
