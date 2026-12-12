use std::collections::{BTreeMap, BTreeSet};

use super::{
    freedman_lane,
    inference_design::{
        align_patient_blocks, validate_permutation_count, validate_two_group_labels,
    },
    numeric::stable_mean,
    CohortInferenceError, InferenceAlternative, InferenceDesign, PatientExchangeabilityBlock,
    PermutationAlternative, MAXIMUM_PATIENTS, MAXIMUM_PATIENT_PERMUTATION_EVALUATIONS,
};

const COVARIATE_MATRIX_NAMESPACE: u64 = 0x636f_765f_6d61_7478;
const COVARIATE_FREEDMAN_LANE_NAMESPACE: u64 = 0x636f_765f_666c_706d;

/// One independent patient's scalar outcome, group, and prespecified nuisance covariate.
#[derive(Clone, Debug)]
pub struct CovariatePatientRecord {
    /// Stable patient identifier.
    pub patient_id: String,
    /// Exact declared group label.
    pub group: String,
    /// Finite scalar outcome.
    pub outcome: f64,
    /// Finite prespecified nuisance covariate.
    pub covariate: f64,
}

/// Frozen one-covariate patient Freedman-Lane design.
#[derive(Clone, Debug)]
pub struct CovariatePermutationSpec {
    /// First group label; the target coefficient is group A minus group B.
    pub group_a: String,
    /// Second group label.
    pub group_b: String,
    /// Positive bounded residual-permutation count.
    pub permutations: usize,
    /// Base deterministic seed.
    pub seed: u64,
    /// Prespecified alternative for the adjusted group coefficient.
    pub alternative: PermutationAlternative,
}

/// Covariate-adjusted whole-patient residual-permutation result.
#[derive(Clone, Debug, PartialEq)]
pub struct CovariatePermutationResult {
    /// Exact covariate-conditional inference design.
    pub inference_design: InferenceDesign,
    /// Whether residual movement was restricted within exact patient blocks.
    pub blocked: bool,
    /// Number of exact blocks, or zero for the unblocked path.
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
    /// Reduced-model column count: intercept plus one covariate, plus one indicator per block after the
    /// first when blocked.
    pub reduced_model_columns: usize,
    /// Full-model column count: reduced columns plus the group indicator.
    pub full_model_columns: usize,
    /// Full-model residual degrees of freedom.
    pub residual_degrees_of_freedom: usize,
    /// Deterministic centering value applied to the nuisance covariate.
    pub covariate_center: f64,
    /// Positive deterministic max-absolute-deviation scale applied to the nuisance covariate.
    pub covariate_scale: f64,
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

/// Test an adjusted patient group coefficient by permuting reduced-model residuals.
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
            crate::require_identifier("patient_id", &record.patient_id)?;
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
    let work = rows.len().checked_mul(spec.permutations).ok_or_else(|| {
        CohortInferenceError::InvalidInput(
            "patient residual-permutation work exceeds the supported limit".into(),
        )
    })?;
    if work > MAXIMUM_PATIENT_PERMUTATION_EVALUATIONS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "patient residual-permutation work exceeds the {MAXIMUM_PATIENT_PERMUTATION_EVALUATIONS}-evaluation limit"
        )));
    }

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

/// Borrow the original patient data while imposing the canonical patient order.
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
        if row.group == spec.group_a {
            group_a_count += 1;
        } else if row.group != spec.group_b {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {patient_id} has undeclared group {:?}",
                row.group
            )));
        }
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

pub(super) struct AdjustedFit {
    pub(super) design: InferenceDesign,
    pub(super) fit: freedman_lane::FreedmanLaneFit,
    pub(super) centers: Vec<f64>,
    pub(super) scales: Vec<f64>,
    pub(super) reduced_columns: usize,
}

/// A named one-column matrix retains its matrix permutation namespace and
/// diagnostics even though its design has the same dimensions as a scalar fit.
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
    let mut centers = Vec::with_capacity(nuisance_count);
    let mut scales = Vec::with_capacity(nuisance_count);
    let mut columns = Vec::with_capacity(nuisance_count + 1);
    for index in 0..nuisance_count {
        let mut values = rows
            .iter()
            .map(|row| row.covariates[index])
            .collect::<Vec<_>>();
        let center = stable_mean(&values)?;
        let scale = values
            .iter()
            .map(|value| (value - center).abs())
            .fold(0.0_f64, f64::max);
        if !scale.is_finite() || scale == 0.0 {
            let label = names.map_or_else(String::new, |names| format!(" {:?}", names[index]));
            return Err(CohortInferenceError::InvalidInput(format!(
                "nuisance covariate{label} must vary on a finite numerical scale"
            )));
        }
        for value in &mut values {
            *value = (*value - center) / scale;
        }
        centers.push(center);
        scales.push(scale);
        columns.push(values);
    }
    let mut outcomes = rows.iter().map(|row| row.outcome).collect::<Vec<_>>();
    let mut groups = rows
        .iter()
        .map(|row| f64::from(row.group == spec.group_a))
        .collect::<Vec<_>>();
    let blocks = assignments
        .map(|assignments| {
            let ids = rows
                .iter()
                .map(|row| row.patient_id.to_owned())
                .collect::<Vec<_>>();
            align_patient_blocks(&ids, assignments, context)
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
        0
    };
    let reduced = (0..rows.len())
        .map(|index| {
            columns
                .iter()
                .map(|column| column[index])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let full = reduced
        .iter()
        .zip(&groups)
        .map(|(reduced, group)| {
            let mut design = Vec::with_capacity(reduced.len() + 1);
            design.extend_from_slice(reduced);
            design.push(*group);
            design
        })
        .collect::<Vec<_>>();
    let target_index = full[0].len() - 1;
    let design = match &blocks {
        Some(blocks) => InferenceDesign::blocked_covariate_conditional_residual_permutation(
            blocks,
            spec.permutations,
            spec.seed,
            namespace,
            inference_alternative(spec.alternative),
        ),
        None => InferenceDesign::covariate_conditional_residual_permutation(
            rows.len(),
            spec.permutations,
            spec.seed,
            namespace,
            inference_alternative(spec.alternative),
        ),
    }
    .map_err(|error| CohortInferenceError::InvalidInput(error.to_string()))?;
    let fit = freedman_lane::fit(
        &outcomes,
        &reduced,
        &full,
        target_index,
        absorbed,
        &design,
        spec.alternative,
    )?;
    Ok(AdjustedFit {
        design,
        fit,
        centers,
        scales,
        reduced_columns: target_index + absorbed,
    })
}

/// Block fixed effects for a blocked residual permutation.
///
/// Residuals permuted within blocks keep each block's mean, so the permutation p-value tests the within-block
/// group contrast. Removing block means from the outcome, the nuisance columns and the group indicator makes
/// the reported coefficient, standard error and statistic describe that same contrast; by Frisch-Waugh-Lovell
/// this equals adding one indicator per block.
struct BlockMeans {
    block_of: Vec<usize>,
    block_count: usize,
}

impl BlockMeans {
    fn new(blocks: &[String], group_a: &[bool]) -> Result<Self, CohortInferenceError> {
        let index = blocks
            .iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
            .map(|(position, label)| (label, position))
            .collect::<BTreeMap<_, _>>();
        let block_of = blocks.iter().map(|label| index[label]).collect::<Vec<_>>();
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

    /// Demean a max-abs-scaled nuisance column; a column constant within every block is collinear with the
    /// block effects.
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

pub(crate) fn inference_alternative(alternative: PermutationAlternative) -> InferenceAlternative {
    match alternative {
        PermutationAlternative::Less => InferenceAlternative::Less,
        PermutationAlternative::Greater => InferenceAlternative::Greater,
        PermutationAlternative::TwoSided => InferenceAlternative::TwoSided,
    }
}
