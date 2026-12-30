use std::collections::{BTreeMap, BTreeSet};

use super::{
    freedman_lane,
    inference_design::{
        align_patient_blocks, design_error, is_group_a, validate_permutation_count,
        validate_permutation_work, validate_two_group_labels,
    },
    numeric::{largest_magnitude, stable_mean},
    require_identifier, CohortInferenceError, InferenceDesign, PatientExchangeabilityBlock,
    PermutationAlternative, MAXIMUM_PATIENTS,
};

pub(super) const MAXIMUM_NUISANCE_COVARIATES: usize = 32;

const COVARIATE_MATRIX_NAMESPACE: u64 = 0x636f_765f_6d61_7478;
const COVARIATE_FREEDMAN_LANE_NAMESPACE: u64 = 0x636f_765f_666c_706d;

#[derive(Clone, Debug)]
pub struct CovariatePatientRecord {
    pub patient_id: String,
    pub group: String,
    pub outcome: f64,
    pub covariate: f64,
}

#[derive(Clone, Debug)]
pub struct CovariatePermutationSpec {
    pub group_a: String,
    pub group_b: String,
    pub permutations: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CovariatePermutationResult {
    pub inference_design: InferenceDesign,
    pub blocked: bool,
    /// Number of exact blocks, or zero for the unblocked path.
    pub block_count: usize,
    pub patient_count: usize,
    pub group_a_count: usize,
    pub group_b_count: usize,
    pub group_a: String,
    pub group_b: String,
    /// Reduced-model column count: intercept plus one covariate, plus one indicator per block after the
    /// first when blocked.
    pub reduced_model_columns: usize,
    pub full_model_columns: usize,
    pub residual_degrees_of_freedom: usize,
    pub covariate_center: f64,
    /// Positive deterministic max-absolute-deviation scale applied to the nuisance covariate.
    pub covariate_scale: f64,
    /// Adjusted group-A-minus-group-B coefficient; within blocks when blocked.
    pub effect_group_a_minus_group_b: f64,
    pub target_standard_error: f64,
    pub studentized_statistic: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

pub fn patient_covariate_freedman_lane(
    records: &[CovariatePatientRecord],
    spec: &CovariatePermutationSpec,
) -> Result<CovariatePermutationResult, CohortInferenceError> {
    execute_covariate_freedman_lane(records, None, spec)
}

/// Restrict reduced-model residual movement within exact patient-ID-keyed blocks, with block fixed effects
/// in the model so the effect and the p-value describe the same within-block contrast.
pub fn patient_blocked_covariate_freedman_lane(
    records: &[CovariatePatientRecord],
    assignments: &[PatientExchangeabilityBlock],
    spec: &CovariatePermutationSpec,
) -> Result<CovariatePermutationResult, CohortInferenceError> {
    execute_covariate_freedman_lane(records, Some(assignments), spec)
}

fn execute_covariate_freedman_lane(
    records: &[CovariatePatientRecord],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &CovariatePermutationSpec,
) -> Result<CovariatePermutationResult, CohortInferenceError> {
    validate_spec(spec)?;
    if records.len() < 6 || records.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "covariate-adjusted inference requires 6 to {MAXIMUM_PATIENTS} patients"
        )));
    }
    let (rows, group_a_count) = canonical_rows(
        spec,
        records.iter().map(|record| {
            require_identifier("patient_id", &record.patient_id)?;
            if !record.outcome.is_finite() || !record.covariate.is_finite() {
                return Err(CohortInferenceError::InvalidInput(
                    "covariate rows require exact non-empty patient IDs and finite values".into(),
                ));
            }
            Ok(Row {
                patient_id: &record.patient_id,
                group: &record.group,
                outcome: record.outcome,
                covariates: std::slice::from_ref(&record.covariate),
            })
        }),
    )?;
    validate_permutation_work(
        rows.len(),
        spec.permutations,
        "patient residual-permutation work",
    )?;

    let adjusted = fit_covariates(&rows, None, assignments, spec)?;
    let observed = adjusted.fit.observed;
    Ok(CovariatePermutationResult {
        blocked: assignments.is_some(),
        block_count: assignments.map_or(0, |_| adjusted.design.block_count()),
        inference_design: adjusted.design,
        patient_count: rows.len(),
        group_a_count,
        group_b_count: rows.len() - group_a_count,
        group_a: spec.group_a.clone(),
        group_b: spec.group_b.clone(),
        reduced_model_columns: adjusted.reduced_columns,
        full_model_columns: adjusted.reduced_columns + 1,
        residual_degrees_of_freedom: observed.residual_degrees_of_freedom,
        covariate_center: adjusted.centers[0],
        covariate_scale: adjusted.scales[0],
        effect_group_a_minus_group_b: observed.target_coefficient,
        target_standard_error: observed.target_standard_error,
        studentized_statistic: observed.target_statistic,
        p_value: adjusted.fit.p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
        alternative: spec.alternative,
    })
}

pub(crate) fn validate_spec(spec: &CovariatePermutationSpec) -> Result<(), CohortInferenceError> {
    validate_two_group_labels(&spec.group_a, &spec.group_b)?;
    validate_permutation_count(spec.permutations)
}

pub(super) struct Row<'a> {
    pub(super) patient_id: &'a str,
    pub(super) group: &'a str,
    pub(super) outcome: f64,
    pub(super) covariates: &'a [f64],
}

pub(super) fn canonical_rows<'a>(
    spec: &CovariatePermutationSpec,
    records: impl Iterator<Item = Result<Row<'a>, CohortInferenceError>>,
) -> Result<(Vec<Row<'a>>, usize), CohortInferenceError> {
    let mut rows = BTreeMap::new();
    let mut group_a_count = 0;
    for record in records {
        let row = record?;
        let patient_id = row.patient_id;
        let in_group_a = is_group_a(patient_id, row.group, &spec.group_a, &spec.group_b)?;
        group_a_count += usize::from(in_group_a);
        if rows.insert(patient_id, row).is_some() {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate patient row: {patient_id}"
            )));
        }
    }
    if group_a_count < 2 || rows.len() - group_a_count < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "each group must contain at least two patients".into(),
        ));
    }
    Ok((rows.into_values().collect(), group_a_count))
}

pub(super) fn validate_nuisance_names(
    subject: &str,
    names: &[String],
) -> Result<(), CohortInferenceError> {
    if names.is_empty() || names.len() > MAXIMUM_NUISANCE_COVARIATES {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{subject} matrix requires 1 to {MAXIMUM_NUISANCE_COVARIATES} nuisance columns"
        )));
    }
    for name in names {
        require_identifier(&format!("{subject} name"), name)?;
    }
    if names.iter().collect::<BTreeSet<_>>().len() != names.len() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{subject} names must be unique"
        )));
    }
    Ok(())
}

pub(super) struct StandardizedColumns {
    pub(super) centers: Vec<f64>,
    pub(super) scales: Vec<f64>,
    pub(super) columns: Vec<Vec<f64>>,
}

pub(super) fn standardize_columns<'a>(
    rows: impl Iterator<Item = &'a [f64]> + Clone,
    count: usize,
    must_vary: impl Fn(usize) -> String,
) -> Result<StandardizedColumns, CohortInferenceError> {
    let mut standardized = StandardizedColumns {
        centers: Vec::with_capacity(count),
        scales: Vec::with_capacity(count),
        columns: Vec::with_capacity(count + 2),
    };
    for index in 0..count {
        let mut values = rows.clone().map(|row| row[index]).collect::<Vec<_>>();
        let center = stable_mean(&values)?;
        let scale = values
            .iter()
            .map(|value| (value - center).abs())
            .fold(0.0_f64, f64::max);
        if !scale.is_finite() || scale == 0.0 {
            return Err(CohortInferenceError::InvalidInput(must_vary(index)));
        }
        for value in &mut values {
            *value = (*value - center) / scale;
        }
        standardized.centers.push(center);
        standardized.scales.push(scale);
        standardized.columns.push(values);
    }
    Ok(standardized)
}

/// Largest magnitude that entered each standardized column, in units of its scale.
pub(super) fn column_magnitudes<'a>(
    raw_rows: impl Iterator<Item = &'a [f64]> + Clone,
    scales: &[f64],
) -> Vec<f64> {
    scales
        .iter()
        .enumerate()
        .map(|(index, scale)| {
            1.0 + largest_magnitude(raw_rows.clone().map(|row| row[index])) / scale
        })
        .collect()
}

pub(super) struct AdjustedFit {
    pub(super) design: InferenceDesign,
    pub(super) fit: freedman_lane::FreedmanLaneFit,
    pub(super) centers: Vec<f64>,
    pub(super) scales: Vec<f64>,
    pub(super) reduced_columns: usize,
}

/// One-column matrices still use the matrix permutation namespace and diagnostics.
pub(super) fn fit_covariates(
    rows: &[Row<'_>],
    names: Option<&[String]>,
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &CovariatePermutationSpec,
) -> Result<AdjustedFit, CohortInferenceError> {
    let (nuisance_count, namespace, context) = match names {
        Some(names) => (names.len(), COVARIATE_MATRIX_NAMESPACE, "covariate matrix"),
        None => (1, COVARIATE_FREEDMAN_LANE_NAMESPACE, "covariate residual"),
    };
    let StandardizedColumns {
        centers,
        scales,
        mut columns,
    } = standardize_columns(
        rows.iter().map(|row| row.covariates),
        nuisance_count,
        |index| {
            let label = names.map_or_else(String::new, |names| format!(" {:?}", names[index]));
            format!("nuisance covariate{label} must vary on a finite numerical scale")
        },
    )?;
    let mut column_magnitudes = column_magnitudes(rows.iter().map(|row| row.covariates), &scales);
    let mut outcomes = rows.iter().map(|row| row.outcome).collect::<Vec<_>>();
    let outcome_magnitude = largest_magnitude(outcomes.iter().copied());
    let mut groups = rows
        .iter()
        .map(|row| f64::from(row.group == spec.group_a))
        .collect::<Vec<_>>();
    let blocks = assignments
        .map(|assignments| {
            align_patient_blocks(rows.iter().map(|row| row.patient_id), assignments, context)
        })
        .transpose()?;

    // Absorbed block means replace the intercept and consume one degree of freedom per block.
    let absorbed = if let Some(blocks) = &blocks {
        let group_a = rows
            .iter()
            .map(|row| row.group == spec.group_a)
            .collect::<Vec<_>>();
        let means = BlockMeans::new(blocks, &group_a)?;
        for (index, column) in columns.iter_mut().enumerate() {
            let name = names.map_or("covariate", |names| names[index].as_str());
            *column = means.demean_nuisance(column, name)?;
        }
        groups = means.demean(&groups);
        outcomes = means.demean(&outcomes);
        means.block_count()
    } else {
        columns.insert(0, vec![1.0; rows.len()]);
        column_magnitudes.insert(0, 1.0);
        0
    };
    let design = match &blocks {
        Some(blocks) => InferenceDesign::blocked_covariate_conditional_residual_permutation(
            blocks,
            spec.permutations,
            spec.seed,
            namespace,
            spec.alternative,
        ),
        None => InferenceDesign::covariate_conditional_residual_permutation(
            rows.len(),
            spec.permutations,
            spec.seed,
            namespace,
            spec.alternative,
        ),
    }
    .map_err(design_error)?;
    let reduced_columns = columns.len() + absorbed;
    let magnitudes = (column_magnitudes, outcome_magnitude);
    let fit = freedman_lane::fit(&outcomes, columns, magnitudes, groups, absorbed, &design)?;
    Ok(AdjustedFit {
        design,
        fit,
        centers,
        scales,
        reduced_columns,
    })
}

/// By Frisch–Waugh–Lovell, demeaning outcome, nuisance and group within blocks absorbs
/// one indicator per block and targets the within-block permutation contrast.
struct BlockMeans {
    block_of: Vec<usize>,
    block_count: usize,
}

impl BlockMeans {
    fn new(blocks: &[&str], group_a: &[bool]) -> Result<Self, CohortInferenceError> {
        let index = blocks
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
            .map(|(position, label)| (label, position))
            .collect::<BTreeMap<_, _>>();
        let block_of = blocks.iter().map(|&label| index[label]).collect::<Vec<_>>();
        let mut groups_seen = vec![[false; 2]; index.len()];
        for (block, is_a) in block_of.iter().zip(group_a) {
            groups_seen[*block][usize::from(*is_a)] = true;
        }
        if !groups_seen.iter().any(|seen| seen[0] && seen[1]) {
            return Err(CohortInferenceError::InvalidInput(
                "no block contains both groups, so the within-block group contrast is undefined"
                    .into(),
            ));
        }
        Ok(Self {
            block_of,
            block_count: index.len(),
        })
    }

    fn block_count(&self) -> usize {
        self.block_count
    }

    fn demean(&self, values: &[f64]) -> Vec<f64> {
        let mut sums = vec![0.0; self.block_count];
        let mut counts = vec![0usize; self.block_count];
        for (block, value) in self.block_of.iter().zip(values) {
            sums[*block] += value;
            counts[*block] += 1;
        }
        values
            .iter()
            .zip(&self.block_of)
            .map(|(value, block)| value - sums[*block] / counts[*block] as f64)
            .collect()
    }

    fn demean_nuisance(
        &self,
        values: &[f64],
        name: &str,
    ) -> Result<Vec<f64>, CohortInferenceError> {
        let within = self.demean(values);
        if within.iter().all(|value| value.abs() <= 1e-12) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "covariate model design is rank deficient: nuisance covariate {name:?} is constant within every block"
            )));
        }
        Ok(within)
    }
}
