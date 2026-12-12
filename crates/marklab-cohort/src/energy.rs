use super::{
    pairwise::PairwiseStatistic, CohortInferenceError, Fingerprint, InferenceDesign,
    PatientExchangeabilityBlock,
};

/// Prespecified negative-type metric for energy distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyMetric {
    /// Exact Euclidean distance over the complete fingerprint.
    Euclidean,
}

/// Frozen patient-level energy-distance design.
#[derive(Clone, Debug)]
pub struct EnergyDistanceSpec {
    /// First group label.
    pub group_a: String,
    /// Second group label.
    pub group_b: String,
    /// Frozen negative-type metric.
    pub metric: EnergyMetric,
    /// Positive bounded permutation count.
    pub permutations: usize,
    /// Base deterministic seed.
    pub seed: u64,
}

/// Patient-level energy-distance permutation result.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyDistanceResult {
    /// Group A patient count.
    pub group_a_count: usize,
    /// Group B patient count.
    pub group_b_count: usize,
    /// Feature dimension.
    pub feature_count: usize,
    /// Frozen metric.
    pub metric: EnergyMetric,
    /// Observed energy V-statistic.
    pub energy_distance: f64,
    /// Inclusive-plus-one one-sided-high p-value.
    pub p_value: f64,
    /// Requested replicate count.
    pub permutations_requested: usize,
    /// Base seed.
    pub seed: u64,
}

/// Patient-level energy-distance result with its exact exchangeability design.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockedEnergyDistanceResult {
    result: EnergyDistanceResult,
    design: InferenceDesign,
}

impl BlockedEnergyDistanceResult {
    /// Permutation-test result computed under the blocked design.
    pub fn result(&self) -> &EnergyDistanceResult {
        &self.result
    }

    /// Exact patient-level exchangeability design used for every replicate.
    pub fn design(&self) -> &InferenceDesign {
        &self.design
    }

    /// Consume the wrapper into its result and design.
    pub fn into_parts(self) -> (EnergyDistanceResult, InferenceDesign) {
        (self.result, self.design)
    }
}

/// Compare patient fingerprint distributions with a frozen exact distance matrix.
pub fn patient_level_energy_distance(
    fingerprints: &[Fingerprint],
    spec: &EnergyDistanceSpec,
) -> Result<EnergyDistanceResult, CohortInferenceError> {
    run(fingerprints, None, spec).map(|test| test.result)
}

/// Compare patient fingerprint distributions within exact exchangeability blocks.
pub fn patient_level_blocked_energy_distance(
    fingerprints: &[Fingerprint],
    assignments: &[PatientExchangeabilityBlock],
    spec: &EnergyDistanceSpec,
) -> Result<BlockedEnergyDistanceResult, CohortInferenceError> {
    run(fingerprints, Some(assignments), spec)
}

fn run(
    fingerprints: &[Fingerprint],
    assignments: Option<&[PatientExchangeabilityBlock]>,
    spec: &EnergyDistanceSpec,
) -> Result<BlockedEnergyDistanceResult, CohortInferenceError> {
    let comparison = PairwiseStatistic::Energy(spec.metric).test(
        fingerprints,
        assignments,
        &spec.group_a,
        &spec.group_b,
        spec.permutations,
        spec.seed,
    )?;
    let result = EnergyDistanceResult {
        group_a_count: comparison.group_a_count,
        group_b_count: fingerprints.len() - comparison.group_a_count,
        feature_count: fingerprints[0].features.len(),
        metric: spec.metric,
        energy_distance: comparison.observed,
        p_value: comparison.p_value,
        permutations_requested: spec.permutations,
        seed: spec.seed,
    };
    Ok(BlockedEnergyDistanceResult {
        result,
        design: comparison.design,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euclidean_energy_matches_hand_oracle() {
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
            features: vec!["x".into()],
            values: vec![x],
        })
        .collect::<Vec<_>>();
        let result = patient_level_energy_distance(
            &fingerprints,
            &EnergyDistanceSpec {
                group_a: "A".into(),
                group_b: "B".into(),
                metric: EnergyMetric::Euclidean,
                permutations: 99,
                seed: 53,
            },
        )
        .expect("energy result");
        assert_eq!(result.energy_distance, 5.5);
    }
}
