use super::{
    pairwise::PairwiseStatistic, BlockedResult, CohortInferenceError, PatientExchangeabilityBlock,
};

#[derive(Clone, Debug)]
pub struct Fingerprint {
    pub patient_id: String,
    pub group: String,
    pub features: Vec<String>,
    pub values: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MmdKernel {
    Linear,
    Rbf { bandwidth: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmdEstimator {
    Unbiased,
    Biased,
}

#[derive(Clone, Debug)]
pub struct MmdPermutationSpec {
    pub group_a: String,
    pub group_b: String,
    pub kernel: MmdKernel,
    pub estimator: MmdEstimator,
    pub permutations: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MmdPermutationResult {
    pub group_a_count: usize,
    pub group_b_count: usize,
    pub feature_count: usize,
    pub kernel: MmdKernel,
    pub estimator: MmdEstimator,
    pub mmd_squared: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
}

pub fn patient_level_mmd(
    fingerprints: &[Fingerprint],
    spec: &MmdPermutationSpec,
) -> Result<MmdPermutationResult, CohortInferenceError> {
    run(fingerprints, None, spec).map(|test| test.result)
}

pub fn patient_level_blocked_mmd(
    fingerprints: &[Fingerprint],
    assignments: &[PatientExchangeabilityBlock],
    spec: &MmdPermutationSpec,
) -> Result<BlockedResult<MmdPermutationResult>, CohortInferenceError> {
    run(fingerprints, Some(assignments), spec)
}

fn run(
    fingerprints: &[Fingerprint],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &MmdPermutationSpec,
) -> Result<BlockedResult<MmdPermutationResult>, CohortInferenceError> {
    let comparison = PairwiseStatistic::Mmd(spec.kernel, spec.estimator).test(
        fingerprints,
        assignments,
        &spec.group_a,
        &spec.group_b,
        spec.permutations,
        spec.seed,
    )?;
    let result = MmdPermutationResult {
        group_a_count: comparison.group_a_count,
        group_b_count: fingerprints.len() - comparison.group_a_count,
        feature_count: fingerprints[0].features.len(),
        kernel: spec.kernel,
        estimator: spec.estimator,
        mmd_squared: comparison.observed,
        p_value: comparison.p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
    };
    Ok(BlockedResult {
        result,
        design: comparison.design,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_mmd_matches_hand_oracles_with_and_without_the_diagonal() {
        let fingerprints = [
            ("a-1", "A", 3.0),
            ("a-2", "A", 5.0),
            ("b-1", "B", 0.0),
            ("b-2", "B", 1.0),
        ]
        .into_iter()
        .map(|(patient, group, x)| Fingerprint {
            patient_id: patient.into(),
            group: group.into(),
            features: vec!["x".into(), "y".into()],
            values: vec![x, 0.0],
        })
        .collect::<Vec<_>>();
        for (estimator, expected) in [
            (MmdEstimator::Unbiased, 11.0),
            (MmdEstimator::Biased, 12.25),
        ] {
            let result = patient_level_mmd(
                &fingerprints,
                &MmdPermutationSpec {
                    group_a: "A".into(),
                    group_b: "B".into(),
                    kernel: MmdKernel::Linear,
                    estimator,
                    permutations: 99,
                    seed: 47,
                },
            )
            .expect("MMD result");
            assert_eq!(result.mmd_squared, expected);
        }
    }
}
