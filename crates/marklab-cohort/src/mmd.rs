use super::{
    pairwise::PairwiseStatistic, CohortInferenceError, InferenceDesign, PatientExchangeabilityBlock,
};

/// One complete finite fingerprint for one independent patient.
#[derive(Clone, Debug)]
pub struct Fingerprint {
    /// Stable patient identifier.
    pub patient_id: String,
    /// Exact declared group label.
    pub group: String,
    /// Exact ordered feature names shared by all patients.
    pub features: Vec<String>,
    /// Finite values aligned to `features`.
    pub values: Vec<f64>,
}

/// Prespecified positive-semidefinite kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MmdKernel {
    /// Ordinary finite dot product.
    Linear,
    /// Gaussian radial-basis kernel with fixed positive bandwidth.
    Rbf { bandwidth: f64 },
}

/// MMD-squared estimator convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmdEstimator {
    /// U-statistic excluding within-group diagonal terms.
    Unbiased,
    /// V-statistic including within-group diagonal terms.
    Biased,
}

/// Frozen patient-level MMD design.
#[derive(Clone, Debug)]
pub struct MmdPermutationSpec {
    /// First group label.
    pub group_a: String,
    /// Second group label.
    pub group_b: String,
    /// Frozen kernel.
    pub kernel: MmdKernel,
    /// Frozen estimator convention.
    pub estimator: MmdEstimator,
    /// Positive bounded permutation count.
    pub permutations: usize,
    /// Base deterministic seed.
    pub seed: u64,
}

/// Patient-level MMD permutation result.
#[derive(Clone, Debug, PartialEq)]
pub struct MmdPermutationResult {
    /// Group A patient count.
    pub group_a_count: usize,
    /// Group B patient count.
    pub group_b_count: usize,
    /// Feature dimension.
    pub feature_count: usize,
    /// Frozen kernel.
    pub kernel: MmdKernel,
    /// Frozen estimator convention.
    pub estimator: MmdEstimator,
    /// Observed MMD-squared statistic.
    pub mmd_squared: f64,
    /// Inclusive-plus-one one-sided-high p-value.
    pub p_value: f64,
    /// Requested replicate count.
    pub permutations_requested: usize,
    /// Base seed.
    pub seed: u64,
}

/// Patient-level MMD result together with its exact exchangeability design.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockedMmdPermutationResult {
    result: MmdPermutationResult,
    design: InferenceDesign,
}

impl BlockedMmdPermutationResult {
    /// Permutation-test result computed under the blocked design.
    pub fn result(&self) -> &MmdPermutationResult {
        &self.result
    }

    /// Exact patient-level exchangeability design used for every replicate.
    pub fn design(&self) -> &InferenceDesign {
        &self.design
    }

    /// Consume the wrapper into its result and design.
    pub fn into_parts(self) -> (MmdPermutationResult, InferenceDesign) {
        (self.result, self.design)
    }
}

/// Compare two patient fingerprint distributions using a frozen reusable kernel matrix.
pub fn patient_level_mmd(
    fingerprints: &[Fingerprint],
    spec: &MmdPermutationSpec,
) -> Result<MmdPermutationResult, CohortInferenceError> {
    run(fingerprints, None, spec).map(|test| test.result)
}

/// Compare two patient fingerprint distributions within exact exchangeability blocks.
pub fn patient_level_blocked_mmd(
    fingerprints: &[Fingerprint],
    assignments: &[PatientExchangeabilityBlock],
    spec: &MmdPermutationSpec,
) -> Result<BlockedMmdPermutationResult, CohortInferenceError> {
    run(fingerprints, Some(assignments), spec)
}

fn run(
    fingerprints: &[Fingerprint],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &MmdPermutationSpec,
) -> Result<BlockedMmdPermutationResult, CohortInferenceError> {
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
    Ok(BlockedMmdPermutationResult {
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
