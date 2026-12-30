use std::collections::HashSet;

use marklab_core::Enclosure;

use super::{
    inference_design::{
        compile_population_independence, is_group_a, validate_permutation_count,
        validate_two_group_labels,
    },
    neumaier_sum,
    numeric::largest_magnitude,
    BlockedResult, CohortInferenceError, InferenceAlternative, PatientExchangeabilityBlock,
    MAXIMUM_PATIENTS,
};

const FUNCTIONAL_PERMUTATION_NAMESPACE: u64 = 0x6675_6e63_5f70_6572;
const MAXIMUM_FUNCTIONAL_EVALUATIONS: usize = 100_000_000;

#[derive(Clone, Debug)]
pub struct FunctionalCurve {
    pub patient_id: String,
    pub group: String,
    pub axis: Vec<f64>,
    pub values: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FunctionalTestStatistic {
    /// Trapezoidal integral of the squared group-mean difference.
    L2,
}

#[derive(Clone, Debug)]
pub struct FunctionalPermutationSpec {
    pub group_a: String,
    pub group_b: String,
    pub statistic: FunctionalTestStatistic,
    pub permutations: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FunctionalPermutationResult {
    pub axis: Vec<f64>,
    pub group_a_count: usize,
    pub group_b_count: usize,
    pub group_a_mean: Vec<f64>,
    pub group_b_mean: Vec<f64>,
    /// Pointwise group-A-minus-group-B difference.
    pub observed_difference: Vec<f64>,
    pub statistic: FunctionalTestStatistic,
    pub observed_statistic: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
}

pub fn functional_two_sample_permutation(
    curves: &[FunctionalCurve],
    spec: &FunctionalPermutationSpec,
) -> Result<FunctionalPermutationResult, CohortInferenceError> {
    run(curves, None, spec).map(|test| test.result)
}

pub fn functional_two_sample_blocked_permutation(
    curves: &[FunctionalCurve],
    assignments: &[PatientExchangeabilityBlock],
    spec: &FunctionalPermutationSpec,
) -> Result<BlockedResult<FunctionalPermutationResult>, CohortInferenceError> {
    run(curves, Some(assignments), spec)
}

fn run(
    curves: &[FunctionalCurve],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &FunctionalPermutationSpec,
) -> Result<BlockedResult<FunctionalPermutationResult>, CohortInferenceError> {
    validate_two_group_labels(&spec.group_a, &spec.group_b)?;
    validate_permutation_count(spec.permutations)?;
    let labels = validate_curves(curves, spec)?;
    let axis_len = curves[0].axis.len();
    let work = curves
        .len()
        .checked_mul(axis_len)
        .and_then(|value| value.checked_mul(spec.permutations + 1))
        .ok_or_else(work_limit_error)?;
    if work > MAXIMUM_FUNCTIONAL_EVALUATIONS {
        return Err(work_limit_error());
    }
    let design = compile_population_independence(
        curves.iter().map(|curve| curve.patient_id.as_str()),
        &labels,
        assignments,
        "curve",
        spec.permutations,
        spec.seed,
        FUNCTIONAL_PERMUTATION_NAMESPACE,
        InferenceAlternative::Greater,
    )?;
    let observed = evaluate(curves, &labels, spec.statistic)?;
    let magnitudes = (0..axis_len)
        .map(|index| largest_magnitude(curves.iter().map(|curve| curve.values[index])))
        .collect::<Vec<_>>();
    // The group means add at most ten units of 2^-53 and the integral one per axis point.
    let norm_error = (axis_len + 10) as f64
        * f64::EPSILON
        * integrated_square(&curves[0].axis, &magnitudes).sqrt();
    let p_value = design.label_p_value(
        &labels,
        Enclosure::squared_norm(observed.statistic, norm_error),
        |labels| {
            let statistic = evaluate(curves, labels, spec.statistic)?.statistic;
            Ok(Enclosure::squared_norm(statistic, norm_error))
        },
    )?;
    let result = FunctionalPermutationResult {
        axis: curves[0].axis.clone(),
        group_a_count: observed.group_a_count,
        group_b_count: observed.group_b_count,
        group_a_mean: observed.group_a_mean,
        group_b_mean: observed.group_b_mean,
        observed_difference: observed.difference,
        statistic: spec.statistic,
        observed_statistic: observed.statistic,
        p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
    };
    Ok(BlockedResult { result, design })
}

fn validate_curves(
    curves: &[FunctionalCurve],
    spec: &FunctionalPermutationSpec,
) -> Result<Vec<bool>, CohortInferenceError> {
    if curves.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "input exceeds the {MAXIMUM_PATIENTS}-patient limit"
        )));
    }
    if curves.is_empty() {
        return Err(CohortInferenceError::InvalidInput(
            "input must contain patient curves".into(),
        ));
    }
    let expected_axis = &curves[0].axis;
    if expected_axis.len() < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "functional inference requires at least two axis points".into(),
        ));
    }
    if expected_axis.iter().any(|value| !value.is_finite())
        || expected_axis.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(CohortInferenceError::InvalidInput(
            "functional axis must be finite and strictly increasing".into(),
        ));
    }
    let mut patients = HashSet::with_capacity(curves.len());
    let mut group_a_count = 0usize;
    let mut labels = Vec::with_capacity(curves.len());
    for curve in curves {
        crate::require_identifier("patient_id", &curve.patient_id)?;
        if !patients.insert(curve.patient_id.as_str()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate patient curve: {}",
                curve.patient_id
            )));
        }
        let in_group_a = is_group_a(
            &curve.patient_id,
            &curve.group,
            &spec.group_a,
            &spec.group_b,
        )?;
        group_a_count += usize::from(in_group_a);
        labels.push(in_group_a);
        if curve.values.len() != expected_axis.len() || curve.axis != *expected_axis {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {} does not use the exact common axis",
                curve.patient_id
            )));
        }
        if curve.values.iter().any(|value| !value.is_finite()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {} curve contains a non-finite value",
                curve.patient_id
            )));
        }
    }
    if group_a_count < 2 || curves.len() - group_a_count < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "each group must contain at least two patient curves".into(),
        ));
    }
    Ok(labels)
}

struct Evaluation {
    group_a_count: usize,
    group_b_count: usize,
    group_a_mean: Vec<f64>,
    group_b_mean: Vec<f64>,
    difference: Vec<f64>,
    statistic: f64,
}

fn evaluate(
    curves: &[FunctionalCurve],
    labels: &[bool],
    statistic: FunctionalTestStatistic,
) -> Result<Evaluation, CohortInferenceError> {
    let group_a_count = labels.iter().filter(|label| **label).count();
    let group_b_count = labels.len() - group_a_count;
    let axis_len = curves[0].axis.len();
    let mut group_a_mean = vec![0.0; axis_len];
    let mut group_b_mean = vec![0.0; axis_len];
    for axis_index in 0..axis_len {
        group_a_mean[axis_index] = neumaier_sum(
            curves
                .iter()
                .zip(labels)
                .filter_map(|(curve, label)| label.then_some(curve.values[axis_index])),
        ) / group_a_count as f64;
        group_b_mean[axis_index] = neumaier_sum(
            curves
                .iter()
                .zip(labels)
                .filter_map(|(curve, label)| (!label).then_some(curve.values[axis_index])),
        ) / group_b_count as f64;
    }
    let difference = group_a_mean
        .iter()
        .zip(&group_b_mean)
        .map(|(a, b)| a - b)
        .collect::<Vec<_>>();
    let value = match statistic {
        FunctionalTestStatistic::L2 => integrated_square(&curves[0].axis, &difference),
    };
    if difference.iter().any(|value| !value.is_finite()) || !value.is_finite() {
        return Err(CohortInferenceError::NumericalFailure(
            "functional statistic produced a non-finite result".into(),
        ));
    }
    Ok(Evaluation {
        group_a_count,
        group_b_count,
        group_a_mean,
        group_b_mean,
        difference,
        statistic: value,
    })
}

/// Trapezoidal integral of the squared values.
fn integrated_square(axis: &[f64], values: &[f64]) -> f64 {
    axis.windows(2)
        .zip(values.windows(2))
        .map(|(axis, values)| {
            let width = axis[1] - axis[0];
            width * (values[0] * values[0] + values[1] * values[1]) / 2.0
        })
        .sum()
}

fn work_limit_error() -> CohortInferenceError {
    CohortInferenceError::InvalidInput(format!(
        "functional patient-by-axis-by-permutation work exceeds the {MAXIMUM_FUNCTIONAL_EVALUATIONS}-evaluation limit"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(patient: &str, group: &str, value: f64) -> FunctionalCurve {
        FunctionalCurve {
            patient_id: patient.into(),
            group: group.into(),
            axis: vec![0.0, 1.0, 2.0],
            values: vec![value; 3],
        }
    }

    #[test]
    fn l2_matches_hand_oracle() {
        let curves = vec![
            curve("a-1", "A", 2.0),
            curve("a-2", "A", 4.0),
            curve("b-1", "B", 0.0),
            curve("b-2", "B", 1.0),
        ];
        let result = functional_two_sample_permutation(
            &curves,
            &FunctionalPermutationSpec {
                group_a: "A".into(),
                group_b: "B".into(),
                statistic: FunctionalTestStatistic::L2,
                permutations: 99,
                seed: 31,
            },
        )
        .expect("functional result");
        assert_eq!(result.observed_difference, vec![2.5, 2.5, 2.5]);
        assert_eq!(result.observed_statistic, 12.5);
    }

    #[test]
    fn signed_zero_is_the_same_axis_point() {
        let mut curves = vec![
            curve("a-1", "A", 2.0),
            curve("a-2", "A", 4.0),
            curve("b-1", "B", 0.0),
            curve("b-2", "B", 1.0),
        ];
        let spec = FunctionalPermutationSpec {
            group_a: "A".into(),
            group_b: "B".into(),
            statistic: FunctionalTestStatistic::L2,
            permutations: 9,
            seed: 31,
        };
        let expected = functional_two_sample_permutation(&curves, &spec).expect("same axis");
        curves[1].axis[0] = -0.0;
        assert_eq!(
            functional_two_sample_permutation(&curves, &spec),
            Ok(expected)
        );
    }

    #[test]
    fn mismatched_axis_is_rejected() {
        let mut curves = vec![
            curve("a-1", "A", 2.0),
            curve("a-2", "A", 4.0),
            curve("b-1", "B", 0.0),
            curve("b-2", "B", 1.0),
        ];
        curves[3].axis[2] = 3.0;
        assert!(
            matches!(functional_two_sample_permutation(&curves, &FunctionalPermutationSpec {
            group_a: "A".into(), group_b: "B".into(), statistic: FunctionalTestStatistic::L2,
            permutations: 9, seed: 31,
        }), Err(CohortInferenceError::InvalidInput(message)) if message.contains("common axis"))
        );
    }
}
