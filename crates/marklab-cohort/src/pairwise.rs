use std::collections::HashSet;

use super::{
    inference_design::{
        compile_population_independence, is_group_a, validate_permutation_count,
        validate_two_group_labels,
    },
    neumaier_sum, CohortInferenceError, EnergyMetric, Fingerprint, InferenceAlternative,
    InferenceDesign, MmdEstimator, MmdKernel, PatientExchangeabilityBlock, MAXIMUM_PATIENTS,
};

const ENERGY_NAMESPACE: u64 = 0x656e_6572_6779_5f70;
const MMD_NAMESPACE: u64 = 0x6d6d_645f_7065_726d;
const MAXIMUM_ELEMENTS: usize = 25_000_000;
const MAXIMUM_EVALUATIONS: usize = 100_000_000;

#[derive(Clone, Copy)]
pub(super) enum PairwiseStatistic {
    Energy(EnergyMetric),
    Mmd(MmdKernel, MmdEstimator),
}

pub(super) struct Comparison {
    pub design: InferenceDesign,
    pub group_a_count: usize,
    pub observed: f64,
    pub p_value: f64,
}

impl PairwiseStatistic {
    pub(super) fn test(
        self,
        fingerprints: &[Fingerprint],
        assignments: Option<&[PatientExchangeabilityBlock]>,
        group_a: &str,
        group_b: &str,
        permutations: usize,
        seed: u64,
    ) -> Result<Comparison, CohortInferenceError> {
        validate_two_group_labels(group_a, group_b)?;
        if let Self::Mmd(MmdKernel::Rbf { bandwidth }, _) = self {
            if !(bandwidth.is_finite() && bandwidth > 0.0) {
                return Err(CohortInferenceError::InvalidInput(
                    "RBF bandwidth must be finite and positive".into(),
                ));
            }
        }
        validate_permutation_count(permutations)?;
        let (namespace, name, matrix_name, work_name) = match self {
            Self::Energy(_) => (
                ENERGY_NAMESPACE,
                "energy distance",
                "energy distance",
                "energy matrix",
            ),
            Self::Mmd(..) => (MMD_NAMESPACE, "MMD", "MMD kernel", "MMD kernel"),
        };
        let (labels, group_a_count) = fingerprint_labels(fingerprints, group_a, group_b, name)?;
        let n = fingerprints.len();
        let elements = n
            .checked_mul(n)
            .filter(|&size| size <= MAXIMUM_ELEMENTS)
            .ok_or_else(|| {
                CohortInferenceError::InvalidInput(format!(
                    "{matrix_name} matrix exceeds the {MAXIMUM_ELEMENTS}-element limit"
                ))
            })?;
        if elements
            .checked_mul(permutations + 1)
            .is_none_or(|work| work > MAXIMUM_EVALUATIONS)
        {
            return Err(CohortInferenceError::InvalidInput(format!(
                "{work_name}-by-permutation work exceeds the {MAXIMUM_EVALUATIONS}-evaluation limit"
            )));
        }

        let design = compile_population_independence(
            fingerprints.iter().map(|p| p.patient_id.as_str()),
            &labels,
            assignments,
            "fingerprint",
            permutations,
            seed,
            namespace,
            InferenceAlternative::Greater,
        )?;
        let matrix = self.matrix(fingerprints)?;
        let mut a = Vec::with_capacity(group_a_count);
        let mut b = Vec::with_capacity(n - group_a_count);
        let mut evaluate = |labels: &[bool]| {
            a.clear();
            b.clear();
            for (i, &in_a) in labels.iter().enumerate() {
                if in_a {
                    a.push(i);
                } else {
                    b.push(i);
                }
            }
            self.evaluate(&matrix, &a, &b)
        };
        let observed = evaluate(&labels)?;
        let p_value = design.label_p_value(&labels, observed, evaluate)?;
        Ok(Comparison {
            design,
            group_a_count,
            observed,
            p_value,
        })
    }

    fn matrix(self, fingerprints: &[Fingerprint]) -> Result<Vec<f64>, CohortInferenceError> {
        let n = fingerprints.len();
        let mut matrix = vec![0.0; n * n];
        for left in 0..n {
            for right in left..n {
                let a = &fingerprints[left].values;
                let b = &fingerprints[right].values;
                let value = match self {
                    Self::Energy(EnergyMetric::Euclidean) => squared_euclidean(a, b).sqrt(),
                    Self::Mmd(MmdKernel::Linear, _) => {
                        neumaier_sum(a.iter().zip(b).map(|(x, y)| x * y))
                    }
                    Self::Mmd(MmdKernel::Rbf { bandwidth }, _) => {
                        let distance = squared_euclidean(a, b);
                        if distance.is_infinite() {
                            0.0
                        } else {
                            (-distance / (2.0 * bandwidth * bandwidth)).exp()
                        }
                    }
                };
                if !value.is_finite() {
                    let message = match self {
                        Self::Energy(_) => "energy metric produced a non-finite distance",
                        Self::Mmd(..) => "kernel evaluation produced a non-finite value",
                    };
                    return Err(CohortInferenceError::NumericalFailure(message.into()));
                }
                matrix[left * n + right] = value;
                matrix[right * n + left] = value;
            }
        }
        Ok(matrix)
    }

    fn evaluate(
        self,
        matrix: &[f64],
        a: &[usize],
        b: &[usize],
    ) -> Result<f64, CohortInferenceError> {
        let n = a.len() + b.len();
        let mean = |left: &[usize], right: &[usize]| {
            neumaier_sum(
                left.iter()
                    .flat_map(|i| right.iter().map(move |j| matrix[i * n + j])),
            ) / (left.len() * right.len()) as f64
        };
        let within = |indices: &[usize]| {
            if matches!(self, Self::Mmd(_, MmdEstimator::Unbiased)) {
                neumaier_sum(indices.iter().flat_map(|i| {
                    indices
                        .iter()
                        .filter_map(move |j| (i != j).then_some(matrix[i * n + j]))
                })) / (indices.len() * (indices.len() - 1)) as f64
            } else {
                mean(indices, indices)
            }
        };
        // Group the terms in each statistic's original floating-point order.
        let (value, name) = match self {
            Self::Energy(_) => (2.0 * mean(a, b) - within(a) - within(b), "energy"),
            Self::Mmd(..) => (within(a) + within(b) - 2.0 * mean(a, b), "MMD"),
        };
        if !value.is_finite() {
            return Err(CohortInferenceError::NumericalFailure(format!(
                "{name} statistic produced a non-finite value"
            )));
        }
        Ok(marklab_numerics::canonical_zero(value))
    }
}

fn fingerprint_labels(
    fingerprints: &[Fingerprint],
    group_a: &str,
    group_b: &str,
    name: &str,
) -> Result<(Vec<bool>, usize), CohortInferenceError> {
    if fingerprints.is_empty() || fingerprints.len() > MAXIMUM_PATIENTS {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{name} requires 1 to {MAXIMUM_PATIENTS} patient fingerprints"
        )));
    }
    let features = &fingerprints[0].features;
    if features.is_empty() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{name} feature names must be non-empty"
        )));
    }
    for feature in features {
        crate::require_identifier(&format!("{name} feature name"), feature)?;
    }
    if features.iter().collect::<HashSet<_>>().len() != features.len() {
        return Err(CohortInferenceError::InvalidInput(format!(
            "{name} feature names must be unique"
        )));
    }
    let mut patient_ids = HashSet::with_capacity(fingerprints.len());
    let mut group_a_count = 0usize;
    let mut labels = Vec::with_capacity(fingerprints.len());
    for fingerprint in fingerprints {
        crate::require_identifier("patient_id", &fingerprint.patient_id)?;
        if !patient_ids.insert(fingerprint.patient_id.as_str()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "duplicate patient fingerprint: {}",
                fingerprint.patient_id
            )));
        }
        let in_group_a = is_group_a(
            &fingerprint.patient_id,
            &fingerprint.group,
            group_a,
            group_b,
        )?;
        group_a_count += usize::from(in_group_a);
        labels.push(in_group_a);
        if fingerprint.features != *features || fingerprint.values.len() != features.len() {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {} does not have the exact complete feature set",
                fingerprint.patient_id
            )));
        }
        if fingerprint.values.iter().any(|value| !value.is_finite()) {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {} has a non-finite feature value",
                fingerprint.patient_id
            )));
        }
    }
    if group_a_count < 2 || fingerprints.len() - group_a_count < 2 {
        return Err(CohortInferenceError::InvalidInput(
            "each group must contain at least two patient fingerprints".into(),
        ));
    }
    Ok((labels, group_a_count))
}

fn squared_euclidean(left: &[f64], right: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    let mut sum_squares = 1.0_f64;
    for (a, b) in left.iter().zip(right) {
        let difference = (a - b).abs();
        if difference.is_infinite() {
            return f64::INFINITY;
        }
        if difference != 0.0 {
            if scale < difference {
                let ratio = scale / difference;
                sum_squares = 1.0 + sum_squares * ratio * ratio;
                scale = difference;
            } else {
                let ratio = difference / scale;
                sum_squares += ratio * ratio;
            }
        }
    }
    if scale == 0.0 {
        0.0
    } else {
        scale * scale * sum_squares
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rbf_kernel_has_unit_diagonal_and_tends_to_zero_at_extreme_distance() {
        let fingerprints = [
            ("a-1", "A", f64::MAX),
            ("a-2", "A", 5.0),
            ("b-1", "B", -f64::MAX),
            ("b-2", "B", 1.0),
        ]
        .into_iter()
        .map(|(patient, group, x)| Fingerprint {
            patient_id: patient.into(),
            group: group.into(),
            features: vec!["x".into()],
            values: vec![x],
        })
        .collect::<Vec<_>>();
        let rbf = PairwiseStatistic::Mmd(MmdKernel::Rbf { bandwidth: 2.0 }, MmdEstimator::Unbiased);
        let matrix = rbf.matrix(&fingerprints).expect("kernel");
        for index in 0..fingerprints.len() {
            assert_eq!(matrix[index * fingerprints.len() + index], 1.0);
        }
        assert_eq!(matrix[2], 0.0);
        assert!(matches!(
            PairwiseStatistic::Energy(EnergyMetric::Euclidean).matrix(&fingerprints),
            Err(CohortInferenceError::NumericalFailure(_))
        ));
    }
}
