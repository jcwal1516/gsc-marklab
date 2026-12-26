use std::collections::BTreeMap;

use super::{
    inference_design::{
        design_error, validate_label_pair, validate_permutation_count, validate_permutation_work,
    },
    numeric::{sample_variance, scaled_mean, zero_spread_statistic, TailCounts},
    CohortInferenceError, InferenceDesign, PermutationAlternative, MAXIMUM_PATIENTS,
};

const PAIRED_SIGN_FLIP_NAMESPACE: u64 = 0x7061_6972_5f73_6967;

#[derive(Clone, Debug)]
pub struct PairedPatientEndpoint {
    pub patient_id: String,
    pub condition: String,
    pub endpoint: f64,
}

#[derive(Clone, Debug)]
pub struct PairedPatientPermutationSpec {
    pub condition_a: String,
    pub condition_b: String,
    pub permutations: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedConditionSummary {
    pub label: String,
    pub mean: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedPatientPermutationResult {
    pub inference_design: InferenceDesign,
    pub pair_count: usize,
    pub condition_a: PairedConditionSummary,
    pub condition_b: PairedConditionSummary,
    pub effect_condition_b_minus_condition_a: f64,
    pub studentized_statistic: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alternative: PermutationAlternative,
}

/// Observed differences with zero spread are an error. A replicate whose flipped differences
/// have zero spread counts as infinitely extreme in the direction of its nonzero mean.
pub fn paired_patient_permutation_test(
    records: &[PairedPatientEndpoint],
    spec: &PairedPatientPermutationSpec,
) -> Result<PairedPatientPermutationResult, CohortInferenceError> {
    validate_conditions(&spec.condition_a, &spec.condition_b, spec.permutations)?;
    if records.len() > MAXIMUM_PATIENTS.saturating_mul(2) {
        return Err(CohortInferenceError::InvalidInput(format!(
            "input exceeds the {}-row paired limit",
            MAXIMUM_PATIENTS * 2
        )));
    }
    let pairs = pair_by_patient(records, &spec.condition_a, &spec.condition_b)?;
    validate_permutation_work(pairs.len(), spec.permutations, "pair-by-permutation work")?;

    let differences = pairs
        .iter()
        .map(|pair| pair.condition_b.endpoint - pair.condition_a.endpoint)
        .collect::<Vec<_>>();
    if differences.iter().any(|difference| !difference.is_finite()) {
        return Err(CohortInferenceError::NumericalFailure(
            "paired subtraction produced a non-finite difference".into(),
        ));
    }
    let observed = studentized_mean(&differences)?;
    let inference_design = InferenceDesign::paired_sign_flip(
        pairs.len(),
        spec.permutations,
        spec.seed,
        PAIRED_SIGN_FLIP_NAMESPACE,
        spec.alternative,
    )
    .map_err(design_error)?;

    let mut tails = TailCounts::default();
    let mut signed = vec![0.0; differences.len()];
    for replicate in 0..spec.permutations {
        let signs = inference_design
            .paired_difference_signs(replicate)
            .map_err(design_error)?;
        for ((target, difference), sign) in signed.iter_mut().zip(&differences).zip(signs.iter()) {
            *target = *difference * f64::from(*sign);
        }
        tails.record(replicate_statistic(&signed)?, observed.statistic);
    }
    let p_value = tails.p_value(&inference_design);

    Ok(PairedPatientPermutationResult {
        inference_design,
        pair_count: pairs.len(),
        condition_a: PairedConditionSummary {
            label: spec.condition_a.clone(),
            mean: scaled_mean(pairs.iter().map(|pair| pair.condition_a.endpoint)).1,
        },
        condition_b: PairedConditionSummary {
            label: spec.condition_b.clone(),
            mean: scaled_mean(pairs.iter().map(|pair| pair.condition_b.endpoint)).1,
        },
        effect_condition_b_minus_condition_a: observed.mean,
        studentized_statistic: observed.statistic,
        p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
        alternative: spec.alternative,
    })
}

pub(super) fn validate_conditions(
    condition_a: &str,
    condition_b: &str,
    permutations: usize,
) -> Result<(), CohortInferenceError> {
    validate_label_pair(
        "condition label",
        condition_a,
        condition_b,
        "must be distinct",
    )?;
    validate_permutation_count(permutations)
}

pub(super) trait PairMember {
    const TOO_FEW: &'static str;
    const DUPLICATE: &'static str;
    const MISSING: &'static str;

    fn checked_key(&self, first: &Self) -> Result<(&str, &str), CohortInferenceError>;
}

impl PairMember for PairedPatientEndpoint {
    const TOO_FEW: &'static str = "paired inference requires at least two complete patient pairs";
    const DUPLICATE: &'static str = "a duplicate condition row";
    const MISSING: &'static str = "a declared condition";

    fn checked_key(&self, _first: &Self) -> Result<(&str, &str), CohortInferenceError> {
        crate::require_identifier("patient_id", &self.patient_id)?;
        if !self.endpoint.is_finite() {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {} has a non-finite endpoint",
                self.patient_id
            )));
        }
        Ok((&self.patient_id, &self.condition))
    }
}

pub(super) struct Pair<'a, R> {
    pub condition_a: &'a R,
    pub condition_b: &'a R,
}

/// Patient ID order fixes the mapping from each seeded sign to a complete pair.
pub(super) fn pair_by_patient<'a, R: PairMember>(
    records: &'a [R],
    condition_a: &str,
    condition_b: &str,
) -> Result<Vec<Pair<'a, R>>, CohortInferenceError> {
    let mut patients = BTreeMap::<&str, (Option<&R>, Option<&R>)>::new();
    for record in records {
        let (patient, condition) = record.checked_key(&records[0])?;
        let (a, b) = patients.entry(patient).or_default();
        let slot = if condition == condition_a {
            a
        } else if condition == condition_b {
            b
        } else {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {patient} has undeclared condition {condition:?}"
            )));
        };
        if slot.replace(record).is_some() {
            return Err(CohortInferenceError::InvalidInput(format!(
                "patient {patient} has {}",
                R::DUPLICATE
            )));
        }
    }
    if patients.len() < 2 {
        return Err(CohortInferenceError::InvalidInput(R::TOO_FEW.into()));
    }
    patients
        .into_iter()
        .map(|(patient, slots)| match slots {
            (Some(condition_a), Some(condition_b)) => Ok(Pair {
                condition_a,
                condition_b,
            }),
            _ => Err(CohortInferenceError::InvalidInput(format!(
                "patient {patient} is missing {}",
                R::MISSING
            ))),
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct StudentizedMean {
    mean: f64,
    statistic: f64,
}

fn studentized_mean(values: &[f64]) -> Result<StudentizedMean, CohortInferenceError> {
    let (mean, standard_error) = mean_and_standard_error(values);
    studentize(mean, standard_error)
}

fn replicate_statistic(values: &[f64]) -> Result<f64, CohortInferenceError> {
    let (mean, standard_error) = mean_and_standard_error(values);
    if standard_error == 0.0 && mean.is_finite() {
        return Ok(zero_spread_statistic(mean));
    }
    Ok(studentize(mean, standard_error)?.statistic)
}

fn mean_and_standard_error(values: &[f64]) -> (f64, f64) {
    let (count, mean) = scaled_mean(values.iter().copied());
    let variance = sample_variance(values.iter().copied(), mean, count);
    (mean, (variance / count as f64).sqrt())
}

fn studentize(mean: f64, standard_error: f64) -> Result<StudentizedMean, CohortInferenceError> {
    if !standard_error.is_finite() || standard_error == 0.0 {
        return Err(CohortInferenceError::NumericalFailure(
            "paired contrast has zero or non-finite standard error".into(),
        ));
    }
    let statistic = mean / standard_error;
    if !mean.is_finite() || !statistic.is_finite() {
        return Err(CohortInferenceError::NumericalFailure(
            "paired contrast produced a non-finite result".into(),
        ));
    }
    Ok(StudentizedMean { mean, statistic })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records() -> Vec<PairedPatientEndpoint> {
        [
            ("p-1", 1.0, 3.0),
            ("p-2", 2.0, 5.0),
            ("p-3", 3.0, 7.0),
            ("p-4", 4.0, 9.0),
        ]
        .into_iter()
        .flat_map(|(patient, a, b)| {
            [
                PairedPatientEndpoint {
                    patient_id: patient.into(),
                    condition: "A".into(),
                    endpoint: a,
                },
                PairedPatientEndpoint {
                    patient_id: patient.into(),
                    condition: "B".into(),
                    endpoint: b,
                },
            ]
        })
        .collect()
    }

    fn spec() -> PairedPatientPermutationSpec {
        PairedPatientPermutationSpec {
            condition_a: "A".into(),
            condition_b: "B".into(),
            permutations: 99,
            seed: 23,
            alternative: PermutationAlternative::Greater,
        }
    }

    #[test]
    fn paired_result_matches_hand_oracle() {
        let result = paired_patient_permutation_test(&records(), &spec()).expect("result");
        assert_eq!(result.condition_a.mean, 2.5);
        assert_eq!(result.condition_b.mean, 6.0);
        assert_eq!(result.effect_condition_b_minus_condition_a, 3.5);
        assert!((result.studentized_statistic - 5.422_176_684_690_384).abs() < 1e-12);
        assert_eq!(result.pair_count, 4);
    }

    #[test]
    fn incomplete_and_duplicate_pairs_are_rejected() {
        let mut incomplete = records();
        incomplete.pop();
        assert!(
            matches!(paired_patient_permutation_test(&incomplete, &spec()), Err(CohortInferenceError::InvalidInput(message)) if message.contains("missing"))
        );
        let mut duplicate = records();
        duplicate.push(duplicate[0].clone());
        assert!(
            matches!(paired_patient_permutation_test(&duplicate, &spec()), Err(CohortInferenceError::InvalidInput(message)) if message.contains("duplicate"))
        );
    }
}
